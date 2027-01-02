#pragma once

#include "bindings/convert.hpp"
#include "bindings/models.hpp"
#include "bindings/publish.hpp"
#include "driver.hpp"

namespace costmodel::binding {

using Candidates = std::vector<ParallelCandidate>;
using Load = std::shared_ptr<const Workload>;

// Never store a live request, hint or delegation authority on a shared Python backend.
struct Frame {
    static inline thread_local Frame* top = nullptr;
    Frame* previous = top;
    RequestContext* request = prediction::active_request();
    const void* instance;
    std::shared_ptr<BoundModels> models;
    Load workload;
    Hardware hardware;
    const Candidates* space;
    const ParallelCandidate* candidate;
    std::exception_ptr fatal;

    Frame(const void* self, const flow::ModelSet& graphs, Load w, Hardware h,
          const Candidates* space, const ParallelCandidate* c, Graph hint = {})
        : instance(self), models(std::make_shared<BoundModels>(graphs, std::move(hint))),
          workload(std::move(w)), hardware(std::move(h)), space(space), candidate(c) {
        models->callback = true;
        top = this;
    }
    ~Frame() {
        models->previous.reset();
        models->attempts.clear();
        top = previous;
    }

    void check() const {
        if (!fatal) return;
        try {
            std::rethrow_exception(fatal);
        } catch (const py::error_already_set& error) {
            // The delegate may already have restored this error to its Python
            // caller. Each further translation needs a fresh, single-use state.
            PyErr_Restore(error.type().inc_ref().ptr(), error.value().inc_ref().ptr(),
                          error.trace().inc_ref().ptr());
            throw py::error_already_set();
        }
    }

    // Converting a lazy result or formatting a rejection can re-enter a delegate.
    template <class F> auto checked(F callback) const {
        std::invoke_result_t<F> result;
        try {
            result = callback();
        } catch (...) {
            check();
            throw;
        }
        check();
        return result;
    }

    void remember_failure(bool recoverable = false) {
        check();
        if (!recoverable && request && request->mode == Mode::real)
            fatal = std::current_exception();
    }

    // Exceptions translated by pybind can be caught by an override. A fatal error
    // still invalidates its result and takes precedence over a later rejection.
    template <class F> static py::object invoke(const void* self, bool compiling, F call) {
        Frame* f = top && top->request == prediction::active_request() ? top : nullptr;
        if (f) f->check();
        try {
            if (f)
                CM_CHECK(f->instance == self && bool(f->candidate) == compiling,
                         "delegate belongs to another backend or method");
            return call(f);
        } catch (const CandidateRejected&) {
            if (f) f->remember_failure(compiling);
            throw;
        } catch (...) {
            if (f) f->remember_failure();
            throw;
        }
    }

    static void authorize(Frame* f, const BoundModels& graphs, Load& w, Hardware& h) {
        CM_CHECK(owned(w) && owned(h), "missing workload or hardware");
        if (!f) {
            CM_CHECK(!graphs.callback, "expired or cross-request delegation");
            return;
        }
        CM_CHECK(f->models.get() == &graphs && original(f->workload, w) && original(f->hardware, h),
                 "delegate arguments belong to another request");
        w = f->workload;
        h = f->hardware;
    }
};

inline Candidates search(const ParallelPlanner& planner, const flow::ModelSet& graphs, Load w, Hardware h,
                         const Candidates& space) {
    auto* ctx = prediction::active_request();
    if (ctx && ctx->mode == Mode::real)
        return prediction::plan(*ctx, graphs, std::move(w), std::move(h), space);
    return planner.ParallelPlanner::search(graphs, std::move(w), std::move(h), space);
}

inline Graph compile(const DistributedCompiler& compiler, const flow::ModelSet& graphs, Load w, Hardware h,
                     const ParallelCandidate& candidate, Graph previous) {
    auto* ctx = prediction::active_request();
    if (ctx && ctx->mode == Mode::real)
        return prediction::compile(*ctx, graphs, std::move(w), std::move(h), candidate, std::move(previous));
    return compiler.DistributedCompiler::compile(graphs, std::move(w), std::move(h), candidate,
                                                 std::move(previous));
}

inline py::object delegate_search(const ParallelPlanner& planner, py::object models, py::object workload,
                                  py::object hardware, py::object candidates) {
    return Frame::invoke(&planner, false, [&](Frame* frame) {
        auto& graphs = models.cast<const BoundModels&>();
        auto w = workload.cast<Load>();
        auto h = hardware.cast<Hardware>();
        Frame::authorize(frame, graphs, w, h);
        auto space = candidates.cast<Candidates>();
        if (frame) {
            frame->check();
            CM_CHECK(std::ranges::equal(space, *frame->space, prediction::same_candidate),
                     "delegate changed search space");
        }
        Candidates rows;
        {
            py::gil_scoped_release release;
            if (frame) rows = search(planner, graphs, std::move(w), std::move(h), space);
            else rows = planner.ParallelPlanner::search(graphs, std::move(w), std::move(h), space);
        }
        return publish_rows(std::move(rows));
    });
}

inline py::object delegate_compile(const DistributedCompiler& compiler, py::object models,
                                   py::object workload, py::object hardware, py::object choice) {
    return Frame::invoke(&compiler, true, [&](Frame* frame) {
        auto& graphs = models.cast<BoundModels&>();
        auto w = workload.cast<Load>();
        auto h = hardware.cast<Hardware>();
        Frame::authorize(frame, graphs, w, h);
        auto& candidate = choice.cast<const ParallelCandidate&>();
        if (frame) {
            frame->check();
            CM_CHECK(prediction::same_candidate(candidate, *frame->candidate), "delegate changed candidate");
        }
        Graph graph;
        try {
            py::gil_scoped_release release;
            if (frame)
                graph = compile(compiler, graphs, std::move(w), std::move(h), candidate, graphs.previous);
            else
                graph = compiler.DistributedCompiler::compile(graphs, std::move(w), std::move(h), candidate,
                                                               nullptr);
        } catch (CandidateRejected& e) {
            if (frame) graphs.attempts = std::move(e.attempts);
            throw;
        }
        return py::cast(std::move(graph));
    });
}

} // namespace costmodel::binding
