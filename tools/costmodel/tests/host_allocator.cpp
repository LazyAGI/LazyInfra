#include "common/budget.hpp"

#include <cstdlib>

// A downstream executable may already replace global allocation for statistics.
// In this case the archive's replacement operators need not be linked at all.
void* operator new(std::size_t n) {
    if (auto* data = std::malloc(n ? n : 1)) return data;
    throw std::bad_alloc();
}
void operator delete(void* data) noexcept { std::free(data); }
void operator delete(void* data, std::size_t) noexcept { std::free(data); }

int main() {
    costmodel::Ledger ledger(1024);
    try {
        costmodel::BudgetScope scope({}, {}, ledger);
    } catch (const costmodel::HostAllocatorError&) {
        auto status = ledger.usage();
        return status.live || status.pending || status.peak;
    }
    return 1;
}
