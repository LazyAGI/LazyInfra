#pragma once

#include "common/types.hpp"

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace costmodel {

struct HostLimit : std::bad_alloc {
    const char* what() const noexcept override { return "costmodel host memory limit exceeded"; }
};

inline Bytes host_bytes(Bytes count, Bytes width, Bytes extra = 0) {
    if (width && count > (std::numeric_limits<Bytes>::max() - extra) / width) throw HostLimit();
    return count * width + extra;
}

class Ledger;

struct Account {
    Ledger* ledger;
    Index id;
    std::atomic<Index> allocations{0};
    std::atomic<Bytes> allocated{0};
};

// Supervised descendants share one physical budget. A local ledger still owns
// each ticket, lease and per-request counter. The mapping lasts until process exit.
struct HostQuota {
    Bytes limit, used;
    static_assert(std::atomic_ref<Bytes>::is_always_lock_free);

    static HostQuota* connect() {
        const char* path = std::getenv("COSTMODEL_HOST_QUOTA");
        if (!path) return nullptr;
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) throw HostLimit();
        struct stat info {};
        void* addr = MAP_FAILED;
        if (!fstat(fd, &info) && info.st_size >= off_t(sizeof(HostQuota)))
            addr = mmap(nullptr, sizeof(HostQuota), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) throw HostLimit();
        return static_cast<HostQuota*>(addr);
    }

    void charge(Bytes extra) {
        std::atomic_ref<Bytes> current(used);
        Bytes before = current.load();
        do {
            if (before > limit || extra > limit - before) throw HostLimit();
        } while (!current.compare_exchange_weak(before, before + extra));
    }
};

class Ticket;
class Lease;

// The ledger outlives all threads, retained native objects and Python views.
class Ledger {
    friend class Ticket;
    friend class Lease;
    std::mutex mutex;
    HostQuota* quota;
    Bytes limit, live = 0, pending = 0, peak = 0;
    std::atomic<Index> next_id{1};

    void grow(Bytes extra) {
        if (extra > limit - live - pending) throw HostLimit();
        if (quota) quota->charge(extra);
        pending += extra;
        peak = std::max(peak, live + pending);
    }

    void refund(Bytes bytes) {
        if (quota && bytes) std::atomic_ref<Bytes>(quota->used).fetch_sub(bytes);
    }

  public:
    struct Usage { Bytes limit, live, pending, peak; };
    explicit Ledger(Bytes bytes, HostQuota* quota = nullptr) : quota(quota), limit(bytes) {}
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

inline Ledger& process_ledger() {
    // A lease may be held by an object whose static destructor runs after this
    // function's first use. Keep the ledger, like the block table, until exit.
    alignas(Ledger) static unsigned char storage[sizeof(Ledger)];
    static Ledger& ledger = *::new (storage) Ledger([]() -> Bytes {
        auto value = std::getenv("COSTMODEL_HOST_BYTES");
        if (!value) return Bytes(4) << 30;
        Bytes bytes = 0;
        auto end = value + std::char_traits<char>::length(value);
        auto result = std::from_chars(value, end, bytes);
        if (result.ec != std::errc{} || result.ptr != end) throw HostLimit();
        return bytes;
    }(), HostQuota::connect());
    return ledger;
}

class BudgetScope {
    static inline thread_local BudgetScope* top = nullptr;
    BudgetScope* previous = top;
    Index pending_allocations = 0;
    Bytes pending_allocated = 0;

  public:
    Ledger& ledger;
    std::shared_ptr<Account> account;
    Ticket ticket;

    explicit BudgetScope(std::shared_ptr<Account> account = {}, Ticket ticket = {},
                         Ledger& ledger = process_ledger())
        : ledger(ledger), account(std::move(account)), ticket(std::move(ticket)) {
        if (this->account && this->account->ledger != &ledger) throw HostLimit();
        top = this;
    }

    // The first scheduler slot can identify its request after a foreign thread
    // has already converted some of its arguments. The ledger was charged then.
    void bind_account(std::shared_ptr<Account> owner) {
        if (!owner || owner->ledger != &ledger || (account && account != owner)) throw HostLimit();
        if (account) return;
        account = std::move(owner);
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
    ~BudgetScope() { top = previous; }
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
