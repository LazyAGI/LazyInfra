#pragma once

#include "common/host_context.hpp"

#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <utility>

namespace costmodel {

inline Bytes host_bytes(Bytes count, Bytes width, Bytes extra = 0) {
    if (width && count > (std::numeric_limits<Bytes>::max() - extra) / width) throw HostLimit();
    return count * width + extra;
}

// Preflight a single normally aligned buffer, including allocator metadata.
// An empty vector does not request an allocation.
Bytes host_allocation_bound(Bytes bytes);

class Ledger;

struct Account {
    Ledger* ledger;
    Index id;
    std::atomic<Index> allocations{0};
    std::atomic<Bytes> allocated{0};
};

// Preserve the two-word quota format used by supervisors and direct readers.
struct HostQuota {
    Bytes limit, used;
    static_assert(std::atomic_ref<Bytes>::is_always_lock_free);

    bool charge(Bytes extra, Bytes& before) {
        std::atomic_ref<Bytes> current(used);
        before = current.load();
        do {
            if (before > limit || extra > limit - before) return false;
        } while (!current.compare_exchange_weak(before, before + extra));
        return true;
    }
};

class FileQuota {
    struct Owner;
    struct State;
    State* state = nullptr;
    HostQuota* quota = nullptr;
    Owner* slot = nullptr;
    int fd = -1, pid = 0;
    Index token = 0;
    std::uint64_t device = 0, inode = 0;

    void identify();
    bool alive(Index id) const noexcept;
    Owner* sweep() noexcept;
    void close_files() noexcept;

  public:
    explicit FileQuota(const char* path);
    FileQuota(const FileQuota&) = delete;
    ~FileQuota();
    void lock() noexcept;
    void unlock() noexcept;
    bool matches(const char* path) const;
    Bytes available() noexcept;
    void reap();
    bool charge(Bytes existing, Bytes extra, HostQuota& snapshot, std::optional<Bytes> reset = {});
    void refund(Bytes bytes) noexcept;
};

class Ticket;
class Lease;

// The ledger outlives all threads, retained native objects and Python views.
class Ledger {
    friend class Ticket;
    friend class Lease;
    std::mutex mutex;
    HostQuota* quota;
    std::optional<FileQuota> file;
    Bytes limit, live = 0, pending = 0, peak = 0;
    std::atomic<Index> next_id{1};

    void grow(Bytes extra) {
        if (extra > limit - live - pending) throw HostLimit(limit, live, pending, peak, extra);
        Bytes before;
        if (quota && !quota->charge(extra, before))
            throw HostLimit(limit, live, pending, peak, extra, quota->limit, before);
        HostQuota snapshot;
        if (file && !file->charge(live + pending, extra, snapshot))
            throw HostLimit(limit, live, pending, peak, extra, snapshot.limit, snapshot.used);
        pending += extra;
        peak = std::max(peak, live + pending);
    }

    void refund(Bytes bytes) {
        if (quota && bytes) std::atomic_ref<Bytes>(quota->used).fetch_sub(bytes);
        if (file && bytes) file->refund(bytes);
    }

  public:
    struct Usage { Bytes limit, live, pending, peak; };
    explicit Ledger(Bytes bytes, HostQuota* quota = nullptr) : quota(quota), limit(bytes) {}
    void share(const char* path, bool dynamic);
    void reap(const char* path);
    void disconnect();
    std::shared_ptr<Account> open() {
        auto account = std::make_shared<Account>();
        account->ledger = this;
        account->id = next_id++;
        return account;
    }
    Usage usage() {
        std::lock_guard guard(mutex);
        return {limit, live, pending, peak};
    }
    // Advisory only. Every dispatch must still reserve its own storage.
    Bytes available() {
        std::lock_guard guard(mutex);
        Bytes remaining = limit - live - pending;
        if (file) return std::min(remaining, file->available());
        if (!quota) return remaining;
        const auto used = std::atomic_ref<Bytes>(quota->used).load();
        return used < quota->limit ? std::min(remaining, quota->limit - used) : 0;
    }
    Ticket reserve(Bytes upper);
    Ticket split(Ticket& ticket, Bytes bytes);
    Lease commit(Ticket&& piece, Bytes actual);
};

class Ticket {
    friend class Ledger;
    Ledger* ledger = nullptr;
    Bytes amount = 0;
    Ticket(Ledger& ledger, Bytes amount) : ledger(&ledger), amount(amount) {}

  public:
    Ticket() = default;
    Ticket(Ticket&& t) noexcept : ledger(t.ledger), amount(std::exchange(t.amount, 0)) {}
    Ticket& operator=(Ticket&& t) noexcept {
        std::swap(ledger, t.ledger);
        std::swap(amount, t.amount);
        return *this;
    }
    Bytes bytes() const { return amount; }
    ~Ticket() {
        if (amount) {
            std::lock_guard guard(ledger->mutex);
            ledger->pending -= amount;
            ledger->refund(amount);
        }
    }
};

class Lease {
    friend class Ledger;
    Ledger* ledger = nullptr;
    Bytes amount = 0;
    Lease(Ledger& ledger, Bytes amount) : ledger(&ledger), amount(amount) {}

  public:
    Lease() = default;
    Lease(Lease&& other) noexcept : ledger(other.ledger), amount(std::exchange(other.amount, 0)) {}
    Lease& operator=(Lease&& other) noexcept {
        std::swap(ledger, other.ledger);
        std::swap(amount, other.amount);
        return *this;
    }
    Bytes bytes() const { return amount; }
    ~Lease() {
        if (amount) {
            std::lock_guard guard(ledger->mutex);
            ledger->live -= amount;
            ledger->refund(amount);
        }
    }
};

inline Ticket Ledger::reserve(Bytes upper) {
    std::lock_guard guard(mutex);
    grow(upper);
    return Ticket(*this, upper);
}

inline Ticket Ledger::split(Ticket& ticket, Bytes bytes) {
    std::lock_guard guard(mutex);
    if (ticket.ledger && ticket.ledger != this) throw HostLimit();
    if (ticket.amount < bytes) grow(bytes - ticket.amount);
    ticket.amount -= std::min(bytes, ticket.amount);
    return Ticket(*this, bytes);
}

inline Lease Ledger::commit(Ticket&& piece, Bytes actual) {
    std::lock_guard guard(mutex);
    if (piece.ledger != this || actual > piece.amount) throw HostLimit();
    refund(piece.amount - actual);
    pending -= std::exchange(piece.amount, 0);
    live += actual;
    return Lease(*this, actual);
}

Ledger& process_ledger();

struct HostAllocatorError : std::exception {
    const char* what() const noexcept override {
        return "costmodel host allocation hooks unavailable";
    }
};

class BudgetScope {
    static inline thread_local BudgetScope* top = nullptr;
    BudgetScope* previous = top;
    HostProgress saved = host_progress;
    Index pending_allocations = 0;
    Bytes pending_allocated = 0;

    struct Probe {};
    BudgetScope(Probe, Ledger& ledger) : ledger(ledger) { top = this; }

    static void require_allocator() {
        // A static-library consumer can supply its own operators, in which case
        // the linker omits host_alloc.o. Check the actual allocation and refund
        // once, before charging a request or constructing its graph.
        static const bool available = [] {
            Ledger trial(4096);
            BudgetScope scope(Probe{}, trial);
            // Force a real matched pair even with allocation elision enabled.
            void* (*volatile allocate)(std::size_t) = ::operator new;
            void (*volatile release)(void*) noexcept = ::operator delete;
            auto* data = allocate(1);
            auto charged = trial.usage().live;
            release(data);
            return charged && !trial.usage().live;
        }();
        if (!available) throw HostAllocatorError();
    }

  public:
    Ledger& ledger;
    std::shared_ptr<Account> account;
    Ticket ticket;

    explicit BudgetScope(std::shared_ptr<Account> account = {}, Ticket ticket = {},
                         Ledger& ledger = process_ledger())
        : ledger(ledger), account(std::move(account)), ticket(std::move(ticket)) {
        require_allocator();
        if (this->account && this->account->ledger != &ledger) throw HostLimit();
        if (this->account) host_progress.request = this->account->id;
        top = this;
    }

    // The first scheduler slot can identify its request after a foreign thread
    // has already converted some of its arguments. The ledger was charged then.
    void bind_account(std::shared_ptr<Account> owner) {
        if (!owner || owner->ledger != &ledger || (account && account != owner)) throw HostLimit();
        if (account) return;
        account = std::move(owner);
        host_progress.request = account->id;
        account->allocations += std::exchange(pending_allocations, 0);
        account->allocated += std::exchange(pending_allocated, 0);
    }

    void record(Bytes bytes) noexcept {
        if (account) {
            ++account->allocations;
            account->allocated += bytes;
        } else {
            ++pending_allocations;
            pending_allocated += bytes;
        }
    }

    BudgetScope(const BudgetScope&) = delete;
    ~BudgetScope() {
        top = previous;
        host_progress = saved;
    }
    static BudgetScope* current() { return top; }
};

inline Ledger& active_ledger() {
    auto* scope = BudgetScope::current();
    return scope ? scope->ledger : process_ledger();
}
inline Ticket reserve(Bytes upper) { return active_ledger().reserve(upper); }
inline Ticket split(Ticket& ticket, Bytes bytes) { return active_ledger().split(ticket, bytes); }
inline Lease commit(Ticket&& piece, Bytes actual) {
    return active_ledger().commit(std::move(piece), actual);
}

} // namespace costmodel
