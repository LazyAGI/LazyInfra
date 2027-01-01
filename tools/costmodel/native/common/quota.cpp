#include "common/budget.hpp"

#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdlib>
#include <fcntl.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace costmodel {
namespace {

// These failures are not allocation refusals and must not trigger retries.
struct QuotaError : std::exception {
    const char* message;
    explicit QuotaError(const char* message) : message(message) {}
    const char* what() const noexcept override { return message; }
};

template<class T> T* map_file(int fd) {
    void* address = mmap(nullptr, sizeof(T), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) throw QuotaError("cannot map host quota");
    return static_cast<T*>(address);
}

int owner_lock(int fd, int operation, Index token) noexcept {
    struct flock lock {};
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = static_cast<off_t>(token);
    lock.l_len = 1;
    int result;
    do {
        result = fcntl(fd, operation, &lock);
    } while (result < 0 && errno == EINTR);
    return result < 0 ? -1 : lock.l_type;
}

Bytes configured_limit() {
    auto value = std::getenv("COSTMODEL_HOST_BYTES");
    if (!value) return Bytes(4) << 30;
    Bytes bytes = 0;
    auto end = value + std::strlen(value);
    auto result = std::from_chars(value, end, bytes);
    if (result.ec != std::errc{} || result.ptr != end) throw HostLimit();
    return bytes;
}

} // namespace

struct FileQuota::Owner {
    Index token;
    Bytes used;
};

// This directory is separate from the legacy quota header. The kernel releases
// a process's byte-range lock on exit, including _exit, exec and SIGKILL.
// Tokens are never recycled even if a PID or an owner slot is reused.
struct FileQuota::State {
    Index sequence, writer;
    Bytes initial;
    Owner owners[4096];
};

FileQuota::FileQuota(const char* path) {
    char name[PATH_MAX];
    int length = std::snprintf(name, sizeof(name), "%s.owners", path);
    if (length < 0 || size_t(length) >= sizeof(name)) throw QuotaError("invalid host quota path");
    int header = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (header < 0) throw QuotaError("cannot open host quota");
    try {
        struct stat info {};
        if (flock(header, LOCK_EX) || fstat(header, &info) || !S_ISREG(info.st_mode) ||
            info.st_size < off_t(sizeof(HostQuota)))
            throw QuotaError("invalid host quota");
        device = info.st_dev;
        inode = info.st_ino;
        quota = map_file<HostQuota>(header);
        fd = open(name, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) ||
            (info.st_size ? info.st_size != off_t(sizeof(State)) : ftruncate(fd, sizeof(State)) != 0))
            throw QuotaError("invalid host quota owner directory");
        state = map_file<State>(fd);
        if (!std::atomic_ref<Index>(state->sequence).load()) state->initial = quota->used;
        identify();
        // Linux keeps the open file description alive through the mapping.
        // Only the owner byte lock should remain after initialization.
        if (flock(header, LOCK_UN)) throw QuotaError("cannot unlock host quota");
    } catch (...) {
        close(header);
        close_files();
        throw;
    }
    close(header);
}

bool FileQuota::matches(const char* path) const {
    struct stat info {};
    return !stat(path, &info) && info.st_dev == device && info.st_ino == inode;
}

void FileQuota::identify() {
    auto id = std::atomic_ref<Index>(state->sequence).fetch_add(1) + 1;
    if (id >= Index(std::numeric_limits<off_t>::max()) || owner_lock(fd, F_SETLK, id) < 0)
        throw QuotaError("cannot register host quota owner");
    token = id;
    pid = getpid();
    slot = nullptr;
}

bool FileQuota::alive(Index id) const noexcept {
    // F_GETLK omits our own locks. An unexpected OS error must not refund
    // another process's reservation.
    return id == token || owner_lock(fd, F_GETLK, id) != F_UNLCK;
}

// The process ledger already serializes its own threads. The uncontended
// interprocess path uses only a shared atomic, with no file lock per block.
void FileQuota::lock() noexcept {
    std::atomic_ref<Index> writer(state->writer);
    Index observed = 0;
    unsigned failures = 0;
    while (!writer.compare_exchange_strong(observed, token)) {
        if (++failures == 64) {
            if (observed && !alive(observed) && writer.compare_exchange_strong(observed, token)) {
                // A previous owner may have stopped between the two writes.
                sweep();
                return;
            }
            failures = 0;
            sched_yield();
        }
        observed = 0;
    }
}

void FileQuota::unlock() noexcept {
    std::atomic_ref<Index>(state->writer).store(0);
}

FileQuota::Owner* FileQuota::sweep() noexcept {
    Bytes total = state->initial;
    Owner* spare = nullptr;
    for (auto& entry : state->owners) {
        if (entry.token && alive(entry.token)) {
            total += entry.used;
        } else {
            entry = {};
            if (!spare) spare = &entry;
        }
    }
    quota->used = total;
    return spare;
}

Bytes FileQuota::available() noexcept {
    // A fork child must claim its own token before using the writer lock.
    if (getpid() != pid) return 0;
    std::lock_guard guard(*this);
    return quota->used < quota->limit ? quota->limit - quota->used : 0;
}

void FileQuota::reap() {
    if (getpid() != pid) identify();
    std::lock_guard guard(*this);
    sweep();
}

bool FileQuota::charge(Bytes existing, Bytes extra, HostQuota& snapshot, std::optional<Bytes> reset) {
    if (getpid() != pid) identify();
    std::lock_guard guard(*this);
    Owner* spare = nullptr;
    if (!slot) {
        spare = sweep();
        if (!spare) throw QuotaError("host quota owner directory is full");
        if (reset && !quota->used && std::none_of(std::begin(state->owners), std::end(state->owners),
                                                  [](const Owner& owner) { return owner.token != 0; }))
            quota->limit = *reset;
        extra += existing;
    } else if (extra > quota->limit - quota->used) {
        sweep();
    }
    snapshot = *quota;
    if (quota->used > quota->limit || extra > quota->limit - quota->used) return false;
    if (spare) {
        slot = spare;
        slot->token = token;
    }
    slot->used += extra;
    quota->used += extra;
    return true;
}

void FileQuota::refund(Bytes bytes) noexcept {
    // A forked child must never repay its parent's allocations. Its first
    // reservation includes the balance it inherited and still holds.
    if (!slot || getpid() != pid) return;
    std::lock_guard guard(*this);
    slot->used -= bytes;
    quota->used -= bytes;
}

void FileQuota::close_files() noexcept {
    if (state) munmap(state, sizeof(State));
    if (quota) munmap(quota, sizeof(HostQuota));
    if (fd >= 0) close(fd);
}

FileQuota::~FileQuota() {
    if (slot && pid == getpid()) {
        std::lock_guard guard(*this);
        quota->used -= slot->used;
        *slot = {};
    }
    close_files();
}

void Ledger::share(const char* path, bool dynamic) {
    std::lock_guard guard(mutex);
    if (quota) throw QuotaError("ledger already has a shared quota");
    if (file) {
        if (!file->matches(path)) throw QuotaError("process already attached to another host quota");
        return;
    }
    file.emplace(path);
    try {
        HostQuota snapshot;
        if (!file->charge(live + pending, 0, snapshot, dynamic ? std::optional(limit) : std::nullopt))
            throw HostLimit(limit, live, pending, peak, live + pending, snapshot.limit, snapshot.used);
    } catch (...) {
        file.reset();
        throw;
    }
}

void Ledger::reap(const char* path) {
    std::lock_guard guard(mutex);
    // Closing a second descriptor to the same file would release this process's
    // record locks. Reuse the attached descriptor when we are also a worker.
    if (file && file->matches(path)) file->reap();
    else FileQuota(path).reap();
}

void Ledger::disconnect() {
    std::lock_guard guard(mutex);
    file.reset();
}

Ledger& process_ledger() {
    // Static destructors may still release local leases after the process has
    // returned its outstanding balance to the supervisor.
    alignas(Ledger) static unsigned char storage[sizeof(Ledger)];
    static Ledger& ledger = []() -> Ledger& {
        auto* result = ::new (storage) Ledger(configured_limit());
        if (const char* path = std::getenv("COSTMODEL_HOST_QUOTA")) {
            auto* flag = std::getenv("COSTMODEL_HOST_QUOTA_DYNAMIC");
            result->share(path, flag && !std::strcmp(flag, "1"));
        }
        std::atexit([] { process_ledger().disconnect(); });
        return *result;
    }();
    return ledger;
}

} // namespace costmodel
