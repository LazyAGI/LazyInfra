#include "bindings/convert.hpp"
#include "progress.hpp"

#include <atomic>
#include <csignal>

namespace costmodel {
namespace {

constexpr Index bug_ns = 300'000'000'000;
constexpr Index timeout_ns = 600'000'000'000;
enum Terminal : Index { running, complete, failed, timed_out };

Terminal verdict(Index elapsed, bool failure, bool ready) {
    if (elapsed > timeout_ns) return timed_out;
    if (failure) return failed;
    return ready ? complete : running;
}

// The launcher and output workers map the same preallocated page. Only the
// launcher can publish a terminal word. Readers observe it with acquire ordering.
class Run {
    enum Word { start, group, submitted, confirmed, error, bug, finish, count };
    using Atomic = std::atomic_ref<Index>;
    static_assert(Atomic::is_always_lock_free);

    py::buffer_info memory;
    pid_t owned_group = 0;
    Atomic cell(Word index) const {
        return Atomic(static_cast<Index*>(memory.ptr)[index]);
    }

  public:
    explicit Run(py::buffer buffer) : memory(buffer.request(true)) {
        CM_CHECK(memory.ndim == 1 && memory.itemsize == 1 && memory.strides[0] == 1 &&
                     size_t(memory.size) >= count * sizeof(Index) &&
                     reinterpret_cast<uintptr_t>(memory.ptr) % Atomic::required_alignment == 0,
                 "invalid supervision page");
    }
    void begin(Index t0) {
        Index blank = 0;
        CM_CHECK(cell(start).compare_exchange_strong(blank, t0), "run already started");
    }
    void attach(Index pgid) {
        Index blank = 0;
        CM_CHECK(pgid > 1 && pgid <= INT_MAX && cell(group).compare_exchange_strong(blank, pgid),
                 "invalid process group");
        owned_group = pid_t(pgid);
    }
    Index submit() {
        CM_CHECK(!cell(finish).load(), "run closed before submission");
        return cell(submitted).fetch_add(1);
    }
    void confirm() {
        CM_CHECK(!cell(finish).load(), "run closed before output confirmation");
        cell(confirmed).fetch_add(1, std::memory_order_release);
    }
    void fail() { cell(error).store(1, std::memory_order_release); }
    auto snapshot() const {
        auto end = cell(finish).load(std::memory_order_acquire);
        return py::make_tuple(cell(start).load(), cell(group).load(), cell(submitted).load(),
                              cell(confirmed).load(), cell(bug).load(), end & 3, end >> 2);
    }

    Index decide(bool exited, bool success, bool drained) {
        auto starts = cell(submitted).load(std::memory_order_acquire);
        auto outputs = cell(confirmed).load(std::memory_order_acquire);
        bool ready = exited && success && drained && starts && starts == outputs;
        bool failure = cell(error).load(std::memory_order_acquire) || (exited && !success) ||
                       (exited && drained && !ready);
        auto elapsed = prediction::now_ns() - cell(start).load();
        if (elapsed > bug_ns) cell(bug).store(1);
        auto status = verdict(elapsed, failure, ready);
        if (!status) return running;
        Index blank = 0;
        if (!cell(finish).compare_exchange_strong(blank, (elapsed << 2) | status))
            return blank & 3;
        if (status != complete && owned_group > 1 && !drained) kill(-owned_group, SIGKILL);
        return status;
    }
};

} // namespace

void bind_watch(py::module_& m) {
    py::class_<Run>(m, "_Run")
        .def(py::init<py::buffer>())
        .def("begin", &Run::begin)
        .def("attach", &Run::attach)
        .def("submit", &Run::submit)
        .def("confirm", &Run::confirm)
        .def("fail", &Run::fail)
        .def("decide", &Run::decide)
        .def("snapshot", &Run::snapshot);
    m.def("_clock_ns", &prediction::now_ns);
    m.def("_progress", &prediction::progress);
    m.def("_verdict", [](Index elapsed, bool failure, bool ready) {
        return py::make_tuple(elapsed > bug_ns, Index(verdict(elapsed, failure, ready)));
    });
}

} // namespace costmodel
