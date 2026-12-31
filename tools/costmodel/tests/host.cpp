#include "common/request.hpp"
#include "ir/key.hpp"

#include <thread>

using namespace costmodel;

int main() {
    {
        flow::Int id = -3;
        std::string value(320, 'x');
        value[7] = '\0';
        flow::Int size = value.size();
        std::string expected(reinterpret_cast<const char*>(&id), sizeof(id));
        expected.append(reinterpret_cast<const char*>(&size), sizeof(size));
        expected.append(value);
        Ledger local(2048);
        {
            BudgetScope scope({}, {}, local);
            flow::Key key;
            key.add(id);
            key.add(value);
            auto result = key.take();
            CM_CHECK(result == expected && local.usage().live >= result.size(), "key bytes or ownership");
        }
        CM_CHECK(!local.usage().live && !local.usage().pending, "key buffer retained");
    }
    Ledger ledger(512);
    auto account = ledger.open();
    {
        BudgetScope scope(account, {}, ledger);
        auto ticket = reserve(384);
        auto part = split(ticket, 128);
        auto used = commit(std::move(part), 80);
        auto status = ledger.usage();
        CM_CHECK(status.live == 80 && status.pending == 256 && status.peak == 384, "incorrect budget split");
        bool refused = false;
        try {
            auto allocation = ::operator new(512);
            ::operator delete(allocation);
        } catch (const HostLimit&) {
            refused = true;
        }
        CM_CHECK(refused, "host limit bypassed");
    }
    {
        constexpr Bytes bytes = 3 * 1024 * 1024;
        Ledger bulk(bytes + 128);
        BudgetScope scope({}, {}, bulk);
        auto ptr = ::operator new(bytes);
        CM_CHECK(bulk.usage().live >= bytes && bulk.usage().live <= bytes + 128, "large allocation size");
        ::operator delete(ptr);
        CM_CHECK(!bulk.usage().live, "large allocation leaked");
        ptr = ::operator new(17, std::align_val_t(32768));
        CM_CHECK(reinterpret_cast<uintptr_t>(ptr) % 32768 == 0, "incorrect aligned allocation");
        ::operator delete(ptr, std::align_val_t(32768));
    }
    {
        HostQuota quota{512, 0};
        Ledger local(512, &quota), remote(512, &quota);
        auto owner = local.open();
        auto wrong = remote.open();
        std::thread worker([&] {
            BudgetScope scope({}, {}, local);
            void* ptr = ::operator new(32);
            Bytes size = local.usage().live;
            ::operator delete(ptr);
            scope.bind_account(owner);
            scope.bind_account(owner);
            CM_CHECK(owner->allocations == 1 && owner->allocated == size, "lost or repeated allocation");
            bool refused = false;
            try {
                scope.bind_account(wrong);
            } catch (const HostLimit&) {
                refused = true;
            }
            CM_CHECK(refused, "foreign account accepted");
        });
        worker.join();
        {
            auto first = local.reserve(256);
            auto second = remote.reserve(256);
            bool refused = false;
            try {
                auto extra = local.reserve(1);
            } catch (const HostLimit&) {
                refused = true;
            }
            CM_CHECK(refused && quota.used == 512, "shared quota bypassed");
        }
        CM_CHECK(!quota.used, "shared quota leaked");
    }
    auto status = ledger.usage();
    CM_CHECK(!status.pending && !status.live, "leaked budget");
    void* allocation;
    {
        BudgetScope scope(account, {}, ledger);
        allocation = ::operator new(32);
    }
    CM_CHECK(ledger.usage().live >= 32, "unaccounted allocation");
    std::thread release([allocation] { ::operator delete(allocation); });
    release.join();
    CM_CHECK(!ledger.usage().live && !ledger.usage().pending, "cross-thread release failed");
}
