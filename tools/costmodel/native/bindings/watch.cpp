#include "bindings/convert.hpp"
#include "progress.hpp"

#include <atomic>
#include <csignal>
#include <fstream>
#include <sstream>

#ifdef __APPLE__
#include <libproc.h>
#elif defined(__linux__)
#include <filesystem>
#include <sys/prctl.h>
#endif

namespace costmodel {
namespace {

constexpr Index bug_ns = 300'000'000'000;
constexpr Index timeout_ns = 600'000'000'000;
enum Terminal : Index { running, complete, failed, timed_out };

// A stale numeric PID is never sufficient authority to signal a process.
Index birth(pid_t pid, pid_t parent = 0) {
    if (pid <= 1) return 0;
#ifdef __APPLE__
    proc_bsdinfo info{};
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info)) return 0;
    if (parent && info.pbi_ppid != uint32_t(parent)) return 0;
    return info.pbi_start_tvsec * 1'000'000 + info.pbi_start_tvusec;
#elif defined(__linux__)
    std::ifstream input("/proc/" + std::to_string(pid) + "/stat");
    std::string row;
    std::getline(input, row);
    auto end = row.rfind(')');
    if (end == std::string::npos) return 0;
    std::istringstream fields(row.substr(end + 1));
    pid_t ppid = 0;
    fields >> row >> ppid;
    if (parent && ppid != parent) return 0;
    for (int field = 5; field < 22; ++field) fields >> row;
    Index ticks = 0;
    fields >> ticks;
    // Linux start ticks are relative to boot. Mix in the boot identifier
    // before persisting the owner, so a reboot invalidates the old clock.
    static const Index boot = [] {
        std::ifstream file("/proc/sys/kernel/random/boot_id");
        std::string id;
        file >> id;
        Index value = 0;
        for (unsigned char c : id) value = value * 131 + c;
        return value;
    }();
    return ticks && boot ? ticks ^ boot : 0;
#else
#error "CostModel process supervision needs Linux or macOS"
#endif
}

// Follow a registered worker's descendants even if they start new sessions.
// Recheck both the parent identity and each edge before admitting another PID.
py::dict children(pid_t parent, Index born) {
    py::dict result;
    if (!born || birth(parent) != born) return result;
    auto add = [&](pid_t pid) {
        if (auto stamp = birth(pid, parent)) result[py::int_(pid)] = stamp;
    };
#ifdef __APPLE__
    std::vector<pid_t> ids(16);
    for (;;) {
        auto size = int(ids.size() * sizeof(pid_t));
        auto used = proc_listchildpids(parent, ids.data(), size);
        // The input length is in bytes. The result counts process IDs.
        if (used < int(ids.size())) {
            for (int i = 0; i < used; ++i) add(ids[i]);
            break;
        }
        ids.resize(ids.size() * 2);
    }
#elif defined(__linux__)
    std::error_code error;
    std::filesystem::directory_iterator task("/proc/" + std::to_string(parent) + "/task", error);
    for (; !error && task != std::filesystem::directory_iterator(); task.increment(error)) {
        std::ifstream list(task->path() / "children");
        pid_t pid;
        while (list >> pid) add(pid);
    }
#endif
    return birth(parent) == born ? result : py::dict();
}

// CPython's profile slot belongs to the current interpreter thread. Preserve
// the installed Python or C profiler, and leave unrelated threads and their
// process launchers untouched. Only successful launcher returns enter Python.
struct LaunchWatch {
    inline static thread_local LaunchWatch* active = nullptr;
    PyThreadState* thread = PyThreadState_Get();
    Py_tracefunc prior = thread->c_profilefunc;
    py::object context = py::reinterpret_borrow<py::object>(thread->c_profileobj);
    PyObject *subprocess, *process, *notify;

    static int observe(PyObject* ctx, PyFrameObject* frame, int event, PyObject* arg) {
        auto& watch = *active;
        if (watch.prior && watch.prior(ctx, frame, event, arg) < 0) return -1;
        if (event != PyTrace_RETURN || !arg) return 0;
        auto* code = reinterpret_cast<PyObject*>(PyFrame_GetCode(frame));
        bool spawned = code == watch.subprocess || code == watch.process;
        Py_DECREF(code);
        if (!spawned) return 0;
        auto* result = PyObject_CallOneArg(watch.notify, reinterpret_cast<PyObject*>(frame));
        if (!result) return -1;
        Py_DECREF(result);
        return 0;
    }

    LaunchWatch(py::handle popen, py::handle start, py::handle callback)
        : subprocess(popen.ptr()), process(start.ptr()), notify(callback.ptr()) {
        active = this;
        PyEval_SetProfile(observe, context ? context.ptr() : Py_None);
    }
    ~LaunchWatch() {
        // A user callback can replace or disable its profiler deliberately.
        if (thread->c_profilefunc == observe) PyEval_SetProfile(prior, context.ptr());
        active = nullptr;
    }
};

Terminal verdict(Index elapsed, bool failure, bool ready) {
    if (elapsed > timeout_ns) return timed_out;
    if (failure) return failed;
    return ready ? complete : running;
}

// The launcher and output workers map the same preallocated page. Only the
// launcher can publish a terminal word. Readers observe it with acquire ordering.
class Run {
    enum Word { start, group, submitted, confirmed, error, bug, finish, born, reaped, count };
    using Atomic = std::atomic_ref<Index>;
    static_assert(Atomic::is_always_lock_free);

    py::buffer_info memory;
    pid_t owned_group = 0;
    Atomic cell(Word index) const {
        return Atomic(static_cast<Index*>(memory.ptr)[index]);
    }
    void writable() const { CM_CHECK(!memory.readonly, "read-only supervision page"); }

  public:
    explicit Run(py::buffer buffer) : memory(buffer.request()) {
        CM_CHECK(memory.ndim == 1 && memory.itemsize == 1 && memory.strides[0] == 1 &&
                     size_t(memory.size) >= count * sizeof(Index) &&
                     reinterpret_cast<uintptr_t>(memory.ptr) % Atomic::required_alignment == 0,
                 "invalid supervision page");
    }
    void begin(Index t0) {
        writable();
        Index blank = 0;
        CM_CHECK(cell(start).compare_exchange_strong(blank, t0), "run already started");
    }
    void attach(Index pgid) {
        writable();
        Index blank = 0;
        CM_CHECK(pgid > 1 && pgid <= INT_MAX && cell(group).compare_exchange_strong(blank, pgid),
                 "invalid process group");
        auto identity = birth(pid_t(pgid));
        cell(born).store(identity);
        if (identity && getpgrp() != pid_t(pgid) && getpgid(pid_t(pgid)) == pid_t(pgid))
            owned_group = pid_t(pgid);
    }
    bool managed() const {
        auto pid = cell(group).load();
        auto identity = cell(born).load();
        return identity && pid > 1 && pid <= INT_MAX && !cell(finish).load() &&
               getpgid(pid_t(pid)) == pid_t(pid) && birth(pid_t(pid)) == identity;
    }
    bool adopt() {
        writable();
        auto pid = cell(group).load();
        if (pid == Index(getpgrp()) || !managed()) return false;
        owned_group = pid_t(pid);
        return true;
    }
    Index submit() {
        writable();
        CM_CHECK(!cell(finish).load(), "run closed before submission");
        return cell(submitted).fetch_add(1);
    }
    void confirm() {
        writable();
        CM_CHECK(!cell(finish).load(), "run closed before output confirmation");
        cell(confirmed).fetch_add(1, std::memory_order_release);
    }
    void fail() {
        writable();
        cell(error).store(1, std::memory_order_release);
    }
    // A timeout decision must precede termination. A separate word records
    // when the owner actually finished checking the group and its members.
    void mark_reaped() {
        writable();
        CM_CHECK(cell(finish).load(), "cannot reap an active prediction");
        Index blank = 0;
        cell(reaped).compare_exchange_strong(blank, prediction::now_ns());
    }
    Index reaped_ns() const { return cell(reaped).load(std::memory_order_acquire); }
    auto snapshot() const {
        auto end = cell(finish).load(std::memory_order_acquire);
        return py::make_tuple(cell(start).load(), cell(group).load(), cell(submitted).load(),
                              cell(confirmed).load(), cell(bug).load(), end & 3, end >> 2);
    }

    Index decide(bool exited, bool success, bool drained, Index elapsed_floor) {
        writable();
        if (auto end = cell(finish).load(std::memory_order_acquire)) return end & 3;
        auto starts = cell(submitted).load(std::memory_order_acquire);
        auto outputs = cell(confirmed).load(std::memory_order_acquire);
        bool ready = exited && success && drained && starts && starts == outputs;
        bool failure = cell(error).load(std::memory_order_acquire) || (exited && !success) ||
                       (exited && drained && !ready);
        auto now = prediction::now_ns();
        auto origin = cell(start).load();
        auto elapsed = std::max(elapsed_floor, now < origin ? Index(0) : now - origin);
        if (elapsed > bug_ns) cell(bug).store(1);
        auto status = verdict(elapsed, failure, ready);
        if (!status) return running;
        Index blank = 0;
        if (!cell(finish).compare_exchange_strong(blank, (elapsed << 2) | status))
            return blank & 3;
        if (status != complete && owned_group > 1 && !drained) {
            // The original leader may already have exited while members
            // remain. A new leader with this PID belongs to another group.
            auto leader = birth(owned_group);
            if (leader == cell(born).load() || (!leader && getpgid(owned_group) < 0 && errno == ESRCH))
                kill(-owned_group, SIGKILL);
        }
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
        .def("mark_reaped", &Run::mark_reaped)
        .def_property_readonly("reaped_ns", &Run::reaped_ns)
        .def("adopt", &Run::adopt)
        .def("managed", &Run::managed)
        .def("decide", &Run::decide, py::arg("exited"), py::arg("success"), py::arg("drained"),
             py::arg("elapsed_floor") = 0)
        .def("snapshot", &Run::snapshot);
    m.def("_clock_ns", &prediction::now_ns);
    m.def("_birth", &birth, py::arg("pid"), py::arg("parent") = 0);
    m.def("_children", &children);
    m.def("_observe_launch", [](py::object call, py::object popen, py::object start, py::object notify) {
        if (LaunchWatch::active) return call();
        LaunchWatch watch(popen, start, notify);
        return call();
    });
    m.def("_adopt_orphans", [] {
#ifdef __linux__
        CM_CHECK(!prctl(PR_SET_CHILD_SUBREAPER, 1), "cannot supervise orphan processes");
#endif
    });
    m.def("_progress", [](const char* stage, const char* state, Index count, bool cache, Index hits, Index misses) {
        prediction::progress(stage, state, count, cache, hits, misses);
        if (int error = prediction::progress_error.exchange(0))
            throw std::system_error(error, std::generic_category(), "progress write failed");
    }, py::call_guard<py::gil_scoped_release>());
    m.def("_verdict", [](Index elapsed, bool failure, bool ready) {
        return py::make_tuple(elapsed > bug_ns, Index(verdict(elapsed, failure, ready)));
    });
}

} // namespace costmodel
