#include "planning/scheduling.hpp"

#include "common/identity.hpp"
#include "common/thread.hpp"
#include "planning/topology.hpp"
#include "progress.hpp"

#include <array>
#include <condition_variable>
#include <deque>
#include <unordered_map>
#include <unordered_set>

namespace costmodel::planning {
namespace {

std::vector<Edge> edges(const Structure& s, std::span<const Submission> rows) {
    std::vector<Edge> arcs;
    const size_t n = s.pred.size();
    arcs.reserve(n);
    if (rows.empty()) {
        for (Index q = 0; q < n; ++q)
            for (auto p : s.pred[q]) arcs.push_back({p, q});
        return arcs;
    }

    // A completion can be named by a hard edge, a wait and a FIFO edge. Do
    // not merge distinct completions that happen to share a rendezvous.
    using Tail = std::optional<Index>;
    std::vector<std::array<Tail, 2>> local(s.g->ranks.size());
    std::vector<std::unordered_map<Index, Tail>> extra;
    std::vector<Index> consumer(n, n);
    for (const auto& row : rows) {
        const Index q = row.phase, rank = s.g->phases[q].rank;
        auto add = [&](Index p, Source source) {
            if (consumer[p] != q) arcs.push_back({p, q, source});
            consumer[p] = q;
        };
        for (Index p : s.pred[q]) add(p, Source::hard);
        for (Index p : row.waits) add(p, Source::wait);
        if (row.stream >= 2 && extra.empty()) extra.resize(local.size());
        Tail& tail = row.stream < 2 ? local[rank][row.stream] : extra[rank][row.stream];
        if (tail) add(*tail, Source::fifo);
        tail = q;
    }
    return arcs;
}

std::string describe_cycle(const Structure& s, const std::vector<Edge>& cycle) {
    std::ostringstream out;
    out << "candidate " << s.g->candidate_id << " dependency cycle";
    auto describe = [&](Index p) {
        out << " phase " << p << " rank " << s.g->phases[p].rank;
        if (s.exchange[p]) out << " exchange " << *s.exchange[p];
    };
    for (auto edge : cycle) {
        out << " [";
        switch (edge.source) {
            case Source::hard: out << "hard"; break;
            case Source::wait: out << "wait"; break;
            case Source::fifo: out << "fifo"; break;
        }
        describe(edge.from);
        out << " ->";
        describe(edge.to);
        out << ']';
    }
    return out.str();
}

std::string field(std::string_view value) {
    return (std::to_string(value.size()) + '#').append(value);
}

Positions locate(const Base& base, bool split) {
    const auto& s = base.structure;
    Positions waits(s.pred.size());
    for (Index q = 0; q < s.pred.size(); ++q) {
        const auto rank = s.g->phases[q].rank;
        for (size_t j = 0; j < s.pred[q].size(); ++j) {
            const Index p = s.pred[q][j];
            if (s.g->phases[p].rank != rank ||
                (split && s.exchange[p].has_value() != s.exchange[q].has_value()))
                waits[q].push_back(j);
        }
    }
    return waits;
}

struct Fill {
    const Base& base;
    const Positions& waits;
    bool split;
    std::span<Submission> rows;

    void operator()(size_t start, size_t end) const {
        const auto& s = base.structure;
        for (size_t i = start; i < end; ++i) {
            auto& row = rows[i];
            const auto q = base.submit[i];
            row.phase = q;
            row.stream = split && s.exchange[q].has_value();
            row.waits.reserve(waits[q].size());
            for (auto j : waits[q]) row.waits.push_back(s.pred[q][j]);
        }
    }
};

} // namespace

Base prepare_schedule(Graph graph) {
    CM_CHECK(owned(graph) && !graph->mock, "expected a real scheduling graph");
    std::unordered_set<std::string_view> devices;
    for (Index r = 0; r < graph->ranks.size(); ++r) {
        auto& name = graph->ranks[r].device;
        CM_CHECK(!name.empty() && devices.insert(name).second,
                 "candidate ", graph->candidate_id, " empty or duplicate device on rank ", r);
    }
    Base base{graph, inspect(*graph)};
    const auto& s = base.structure;
    auto hard = edges(s, {});
    if (auto raw = order(s.root, hard, false, false); !raw.cycle.empty())
        throw flow::Error(describe_cycle(s, raw.cycle));
    if (s.root.empty()) {
        base.refusal = "candidate " + graph->candidate_id + " has no phases";
        return base;
    }
    auto walk = order(s.root, hard, true, true);
    if (!walk.cycle.empty()) {
        base.refusal = describe_cycle(s, walk.cycle);
        return base;
    }
    base.position.resize(s.root.size());
    base.submit.reserve(s.root.size());
    for (Index i = 0; i < walk.sequence.size(); ++i) {
        const auto unit = walk.sequence[i];
        base.position[unit] = i;
        if (auto e = s.exchange[unit]) {
            const auto& endpoints = graph->exchanges[*e].endpoints;
            base.submit.insert(base.submit.end(), endpoints.begin(), endpoints.end());
        } else {
            base.submit.push_back(unit);
        }
    }
    return base;
}

void check_plan(const Base& base, const Plan& plan, bool builtin) {
    CM_CHECK(owned(plan) && original(plan->graph, base.graph), "strategy returned a plan for another graph");
    CM_CHECK(!plan->mock && !plan->plan_id.empty() && !plan->strategy.empty() && !base.graph->phases.empty(),
             "invalid plan for candidate ", base.graph->candidate_id);
    const auto& s = base.structure;
    check_rows(s, plan->submissions);
    auto arcs = edges(s, plan->submissions);
    if (builtin) {
        for (auto edge : arcs)
            CM_CHECK(base.position[s.root[edge.from]] < base.position[s.root[edge.to]],
                     "backwards edge in built-in plan ", plan->plan_id);
    } else if (auto walk = order(s.root, arcs, true, false); !walk.cycle.empty()) {
        throw flow::Error(describe_cycle(s, walk.cycle));
    }
}

std::string slot_id(std::string_view candidate, Index slot, std::string_view raw) {
    return field(candidate) + field(std::to_string(slot)) + field(raw);
}

// One queue for all concurrent subtables of a candidate. A job is published
// atomically; its caller owns all buffers until every interval has finished.
class FillPool {
    struct Job {
        Fill fill;
        size_t remaining, first_error, next = 0;
        std::exception_ptr error;
        std::condition_variable done;
    };
    static inline thread_local FillPool* running = nullptr;
    Work& work;
    size_t count;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Job*> queue;
    std::vector<WorkerThread> threads;
    bool stopping = false;

    void serve() {
        running = this;
        for (;;) {
            std::unique_lock guard(mutex);
            ready.wait(guard, [&] { return stopping || !queue.empty(); });
            if (stopping) return;
            Job& job = *queue.front();
            const auto index = job.next++;
            if (job.next == count) queue.pop_front();
            guard.unlock();

            const size_t n = job.fill.rows.size(), extra = n % count;
            const size_t begin = index * (n / count) + std::min(extra, index);
            const size_t end = begin + n / count + (index < extra);
            std::exception_ptr failure;
            try {
                BudgetScope scope(work.account, {}, work.ledger);
                job.fill(begin, end);
                prediction::progress("schedule", "fill", end - begin, work.reuse);
            } catch (...) {
                failure = std::current_exception();
            }
            guard.lock();
            if (failure && index < job.first_error) {
                job.first_error = index;
                job.error = std::move(failure);
            }
            if (!--job.remaining) job.done.notify_one();
        }
    }

    void stop() {
        {
            std::lock_guard guard(mutex);
            stopping = true;
        }
        ready.notify_all();
        threads.clear();
    }

  public:
    explicit FillPool(Work& work) : work(work), count(std::min(work.workers, work.base.submit.size())) {
        threads.reserve(count);
        try {
            for (size_t i = 0; i < count; ++i) threads.emplace_back([this] { serve(); });
        } catch (const HostLimit&) {
            // Nothing has been queued. Fix the pool at the number of stacks
            // already reserved instead of replaying the strategy callback.
            if (threads.empty()) throw;
            count = threads.size();
        } catch (...) {
            stop();
            throw;
        }
    }
    ~FillPool() { stop(); }

    void run(Fill fill) {
        if (running == this) return fill(0, fill.rows.size());
        Job job{fill, count, count};
        std::unique_lock guard(mutex);
        queue.push_back(&job);
        ready.notify_all();
        job.done.wait(guard, [&] { return job.remaining == 0; });
        guard.unlock();
        if (job.error) std::rethrow_exception(job.error);
    }
};

Work::Work(Base&& base, bool reuse, size_t workers)
    : base(std::move(base)), reuse(reuse), workers(workers) {
    CM_CHECK(workers, "schedule workers must be positive");
}
Work::~Work() = default;

const Positions& Work::positions(bool split) {
    bool created = false;
    std::call_once(located[split], [&] {
        waits[split] = locate(base, split);
        created = true;
    });
    if (created) ++misses[split];
    else ++hits[split];
    return waits[split];
}

thread_local Frame* current = nullptr;
Frame::Frame(Work& work, Index slot, const ScheduleStrategy* target)
    : work(work), slot(slot), target(target), outer(std::exchange(current, this)) {}
Frame::~Frame() { current = outer; }

struct Builtin final : ScheduleStrategy {
    const bool split;
    explicit Builtin(bool split) : split(split) {}

    Plan schedule(Graph graph) const override {
        EntryBudget budget;
        Frame* frame = current && current->target == this && original(current->work.base.graph, graph)
                           ? current : nullptr;
        Work* work = frame ? &frame->work : nullptr;
        std::optional<Base> local;
        if (!work || !work->reuse) local.emplace(prepare_schedule(graph));
        const Base& base = local ? *local : work->base;
        if (!base.refusal.empty()) throw StrategyRejected(base.refusal);

        std::string name = split ? "two-stream" : "fifo";
        auto id = frame ? slot_id(graph->candidate_id, frame->slot, name)
                        : field(graph->candidate_id) + field(name);
        Positions own;
        if (local) {
            own = locate(base, split);
            if (work) ++work->misses[split];
        }
        const auto& positions = local ? own : work->positions(split);
        std::vector<Submission> rows(base.submit.size());
        Fill fill{base, positions, split, rows};
        if (work) {
            std::call_once(work->started, [&] { work->pool = std::make_unique<FillPool>(*work); });
            work->pool->run(fill);
        } else {
            fill(0, rows.size());
        }
        auto plan = std::make_shared<const ExecutablePlan>(graph, std::move(id), std::move(name),
                                                           std::move(rows), false);
        check_plan(base, plan, true);
        if (frame) frame->built = plan;
        return plan;
    }
};

} // namespace costmodel::planning

namespace costmodel {

std::shared_ptr<const ScheduleStrategy> make_strategy(bool split) {
    return std::make_shared<planning::Builtin>(split);
}

} // namespace costmodel
