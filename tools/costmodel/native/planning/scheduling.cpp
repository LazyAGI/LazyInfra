#include "planning/scheduling.hpp"

#include "common/identity.hpp"
#include "common/text.hpp"
#include "common/thread.hpp"
#include "planning/topology.hpp"
#include "progress.hpp"

#include <array>
#include <condition_variable>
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
            for (auto j : waits[q]) row.waits.push_back(s.pred[q][j]);
        }
    }
};

struct Filling {
    static inline thread_local Filling* current = nullptr;
    Work& work;
    Filling* outer;

    explicit Filling(Work& work) : work(work), outer(std::exchange(current, this)) {}
    ~Filling() { current = outer; }

    static bool inside(const Work& work) {
        for (auto* p = current; p; p = p->outer)
            if (&p->work == &work) return true;
        return false;
    }
};

void run_range(Work& work, Index slot, const FillRange& fill, size_t begin, size_t end) {
    BudgetScope scope(work.account, {}, work.ledger);
    Filling active(work);
    fill(begin, end);
    prediction::progress("schedule", "fill", end - begin, work.reuse, 0, 0, slot + 1);
}

} // namespace

Base prepare_schedule(Graph graph, Structure verified) {
    CM_CHECK(owned(graph) && !graph->mock, "expected a real scheduling graph");
    CM_CHECK(!verified.g || verified.g == graph.get(), "structure belongs to another graph");
    std::unordered_set<std::string_view> devices;
    for (Index r = 0; r < graph->ranks.size(); ++r) {
        auto& name = graph->ranks[r].device;
        CM_CHECK(!name.empty() && devices.insert(name).second,
                 "candidate ", graph->candidate_id, " empty or duplicate device on rank ", r);
    }
    Base base{graph, verified.g ? std::move(verified) : inspect(*graph)};
    const auto& s = base.structure;
    auto hard = edges(s, {});
    if (auto raw = order(s.root, hard, false, false); !raw.cycle.empty())
        throw flow::Error(describe_cycle(s, raw.cycle));
    if (s.root.empty()) {
        base.refusal = join_text({"candidate ", graph->candidate_id, " has no phases"});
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
    const auto number = std::to_string(slot);
    return join_text({std::to_string(candidate.size()), "#", candidate,
                      std::to_string(number.size()), "#", number, std::to_string(raw.size()), "#", raw});
}

// One queue for all concurrent subtables of a candidate. A job is published
// atomically; its caller owns all buffers until every interval has finished.
class FillPool {
    struct Job {
        const FillRange& fill;
        Index slot;
        size_t remaining, first_error, next = 0;
        std::exception_ptr error;
        std::condition_variable done;
        Job* following = nullptr;
    };
    Work& work;
    size_t count;
    std::mutex mutex;
    std::condition_variable ready;
    Job* head = nullptr;
    Job* tail = nullptr;
    std::vector<WorkerThread> threads;
    bool stopping = false;

    void serve() {
        for (;;) {
            std::unique_lock guard(mutex);
            ready.wait(guard, [&] { return stopping || head; });
            if (stopping) return;
            Job& job = *head;
            const auto index = job.next++;
            if (job.next == count) {
                head = job.following;
                if (!head) tail = nullptr;
            }
            guard.unlock();

            const size_t n = work.base.submit.size(), extra = n % count;
            const size_t begin = index * (n / count) + std::min(extra, index);
            const size_t end = begin + n / count + (index < extra);
            std::exception_ptr failure;
            try {
                run_range(work, job.slot, job.fill, begin, end);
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
            if (threads.size() < 2) {
                stop();
                throw;
            }
            count = threads.size();
        } catch (...) {
            stop();
            throw;
        }
    }
    ~FillPool() { stop(); }

    void run(Index slot, const FillRange& fill) {
        Job job{fill, slot, count, count};
        std::unique_lock guard(mutex);
        // All job storage belongs to the submitter. Enqueuing cannot exhaust
        // the last bytes after the workers have reserved their stacks.
        if (tail) tail->following = &job;
        else head = &job;
        tail = &job;
        ready.notify_all();
        job.done.wait(guard, [&] { return job.remaining == 0; });
        guard.unlock();
        if (job.error) std::rethrow_exception(job.error);
    }
};

Work::Work(Base&& base, bool reuse, size_t workers, bool retain)
    : base(std::move(base)), reuse(reuse), workers(workers), retain(retain),
      serial(workers == 1 || this->base.submit.size() <= 1) {
    CM_CHECK(workers, "schedule workers must be positive");
}
Work::~Work() = default;

void Work::fill(Index slot, const FillRange& range) {
    const auto n = base.submit.size();
    if (Filling::inside(*this)) return run_range(*this, slot, range, 0, n);
    std::unique_lock lock(permit);
    if (!serial && !pool) {
        try {
            pool = std::make_unique<FillPool>(*this);
        } catch (const HostLimit&) {
            serial = true;
        }
    }
    // Every concurrent subtable shares this permit in the inline case.
    if (serial) return run_range(*this, slot, range, 0, n);
    ++active;
    lock.unlock();
    struct Finish {
        Work& work;
        ~Finish() {
            std::lock_guard lock(work.permit);
            if (!--work.active && !work.retain) work.pool.reset();
        }
    } finish{*this};
    pool->run(slot, range);
}

bool Work::release_idle() {
    if (Filling::inside(*this)) return false;
    std::lock_guard lock(permit);
    if (active || !pool) return false;
    pool.reset();
    serial = true;
    return true;
}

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
        // Retain a pool between consecutive built-in slots when affordable.
        // On pressure, repeat only the failed pure allocation or validation.
        auto with_space = [work](auto operation) -> decltype(auto) {
            try {
                return operation();
            } catch (const HostLimit&) {
                if (!work || !work->release_idle()) throw;
                return operation();
            }
        };
        std::optional<Base> local;
        if (!work || !work->reuse) local.emplace(with_space([&] { return prepare_schedule(graph); }));
        const Base& base = local ? *local : work->base;
        if (!base.refusal.empty()) throw StrategyRejected(base.refusal);

        std::string name = split ? "two-stream" : "fifo";
        auto id = with_space([&] {
            return frame ? slot_id(graph->candidate_id, frame->slot, name)
                         : join_text({std::to_string(graph->candidate_id.size()), "#", graph->candidate_id,
                                      std::to_string(name.size()), "#", name});
        });
        Positions own;
        if (local) {
            own = with_space([&] { return locate(base, split); });
            if (work) ++work->misses[split];
        }
        const auto& positions = local ? own : with_space([&]() -> const Positions& {
            return work->positions(split);
        });
        auto rows = with_space([&] {
            std::vector<Submission> result(base.submit.size());
            // Acquire the exact output storage before admitting extra stacks.
            for (size_t i = 0; i < result.size(); ++i)
                result[i].waits.reserve(positions[base.submit[i]].size());
            return result;
        });
        Fill fill{base, positions, split, rows};
        if (work) {
            work->fill(frame->slot, std::cref(fill));
        } else {
            fill(0, rows.size());
        }
        auto plan = with_space([&] {
            return std::make_shared<const ExecutablePlan>(graph, std::move(id), std::move(name),
                                                          std::move(rows), false);
        });
        with_space([&] { check_plan(base, plan, true); });
        if (frame) frame->built = plan;
        return plan;
    }
};

bool builtin_table(const Scheduler& scheduler, const Scheduler::Strategies& rules) {
    // An external scheduler or strategy can allocate or retain arbitrary
    // objects. Its overlapping submissions share workers only while active.
    return typeid(scheduler) == typeid(Scheduler) && std::ranges::all_of(rules, [](const auto& rule) {
        return owned(rule) && dynamic_cast<const Builtin*>(rule.get()) != nullptr;
    });
}

} // namespace costmodel::planning

namespace costmodel {

std::shared_ptr<const ScheduleStrategy> make_strategy(bool split) {
    return std::make_shared<planning::Builtin>(split);
}

} // namespace costmodel
