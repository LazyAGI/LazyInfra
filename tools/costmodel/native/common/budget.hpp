#pragma once

#include "common/types.hpp"

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>

namespace costmodel {

struct HostLimit : std::bad_alloc {
    const char* what() const noexcept override { return "costmodel host memory limit exceeded"; }
};

inline Bytes host_bytes(Bytes count, Bytes width, Bytes extra = 0) {
    if (width && count > (std::numeric_limits<Bytes>::max() - extra) / width) throw HostLimit();
    return count * width + extra;
}

struct Account {
    Index id;
    std::atomic<Index> allocations{0};
    std::atomic<Bytes> allocated{0};
};

class Ledger;
class Ticket;
class Lease;

// The ledger outlives all threads, retained native objects and Python views.
class Ledger {
    friend class Ticket;
    friend class Lease;
    std::mutex mutex;
    Bytes limit, live = 0, pending = 0, peak = 0;
    std::atomic<Index> next_id{1};

    void grow(Bytes extra) {
        if (extra > limit - live - pending) throw HostLimit();
        pending += extra;
        peak = std::max(peak, live + pending);
    }

  public:
    struct Usage { Bytes limit, live, pending, peak; };
    explicit Ledger(Bytes bytes) : limit(bytes) {}
    std::shared_ptr<Account> open() {
        auto account = std::make_shared<Account>();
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
    pending -= std::exchange(piece.amount, 0);
    live += actual;
    return Lease(*this, actual);
}

inline Ledger& process_ledger() {
    static Ledger ledger([]() -> Bytes {
        auto value = std::getenv("COSTMODEL_HOST_BYTES");
        if (!value) return Bytes(4) << 30;
        Bytes bytes = 0;
        auto end = value + std::char_traits<char>::length(value);
        auto result = std::from_chars(value, end, bytes);
        if (result.ec != std::errc{} || result.ptr != end) throw HostLimit();
        return bytes;
    }());
    return ledger;
}

class BudgetScope {
    static inline thread_local BudgetScope* top = nullptr;
    BudgetScope* previous = top;
  public:
    Ledger& ledger;
    std::shared_ptr<Account> account;
    Ticket ticket;

    explicit BudgetScope(std::shared_ptr<Account> account = {}, Ticket ticket = {},
                         Ledger& ledger = process_ledger())
        : ledger(ledger), account(std::move(account)), ticket(std::move(ticket)) {
        top = this;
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
