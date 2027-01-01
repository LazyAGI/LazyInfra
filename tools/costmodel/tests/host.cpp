#include "common/request.hpp"
#include "common/host_blocks.hpp"
#include "ir/key.hpp"

#include <barrier>
#include <string_view>
#include <thread>

using namespace costmodel;

namespace {

// This object predates initialization of both the block table and the ledger.
struct LastOwner {
    void* data = nullptr;
    ~LastOwner() { ::operator delete(data); }
} owner;

void check_reused_address() {
    // Recreate a foreign free deterministically without relying on malloc reuse.
    using namespace host_blocks;
    HostQuota quota{208, 0};
    Ledger first(208, &quota), second(208, &quota);
    auto* address = ::operator new(80);
    auto install = [&](Ledger& ledger, Bytes bytes) {
        auto lease = ledger.commit(ledger.reserve(bytes), bytes);
        auto* storage = std::malloc(sizeof(Block));
        CM_CHECK(storage, "record allocation failed");
        auto* record = ::new (storage) Block{{}, address, std::move(lease)};
        bucket(address).install(*record);
    };
    auto before = recovered_records.load();
    install(first, 80);
    bool refused = false;
    try {
        install(second, 129);
    } catch (const HostLimit&) {
        refused = true;
    }
    CM_CHECK(refused && first.usage().live == 80 && !second.usage().pending && quota.used == 80);
    install(second, 128);
    CM_CHECK(!first.usage().live && second.usage().live == 128 && quota.used == 128);
    install(first, 80);
    CM_CHECK(first.usage().live == 80 && !second.usage().live && quota.used == 80);
    // The reused address can also cross from one index to the other. No
    // mapping is live here. Replacing its record must not free this storage.
    auto* storage = std::malloc(sizeof(Mapping));
    CM_CHECK(storage, "record allocation failed");
    auto lease = second.commit(second.reserve(128), 128);
    auto* mapped = ::new (storage) Mapping{{{}, address, std::move(lease)}, nullptr, 0};
    bucket(address).install(*mapped);
    CM_CHECK(!first.usage().live && second.usage().live == 128 && quota.used == 128);
    install(first, 80);
    CM_CHECK(first.usage().live == 80 && !second.usage().live && quota.used == 80);
    ::operator delete(address);
    CM_CHECK(!first.usage().live && !quota.used && recovered_records.load() == before + 4);
}

void check_json_release() {
    // Both ordinary scope exit and unwinding must be safe at zero headroom.
    using flow::Json;
    using flow::json_text::operator==;
    static_assert(std::is_same_v<Json, nlohmann::json>);
    Ledger ledger(32 * 1024 * 1024);
    BudgetScope scope({}, {}, ledger);
    for (bool fail : {false, true}) {
        Json value = Json::array({1, "leaf", Json::binary({1, 0, 2})});
        for (int i = 0; i < 1024; ++i) {
            Json next = i % 2 ? Json::array() : Json::object();
            if (next.is_array()) next.push_back(std::move(value));
            else next["child"] = std::move(value);
            value = std::move(next);
        }
        Json batch = Json::array();
        batch.push_back(std::move(value));
        batch.get_ref<Json::array_t&>().resize(65536);
        batch[1] = "S";
        batch[2] = "";
        batch[3] = std::string("a\0z", 3);
        auto before = ledger.usage();
        auto remaining = reserve(before.limit - before.live);
        CM_CHECK("S" == batch[1] && batch[2] == "" && !(batch[3] == "a") && !(batch[4] == "null"),
                 "JSON string comparison changed");
        CM_CHECK(flow::has(batch, "S"), "symbolic dimension lookup failed");
        bool refused = false;
        try {
            Json stored = std::move(batch);
            if (fail) {
                auto copy = stored;
            }
        } catch (const HostLimit&) {
            refused = true;
        }
        auto after = ledger.usage();
        CM_CHECK(refused == fail, "only a JSON copy should fail at zero headroom");
        CM_CHECK(!after.live && after.pending == remaining.bytes(), "JSON release leaked storage");
    }
}

void check_shared_reservations() {
    HostQuota quota{512, 0};
    Ledger ledgers[] = {Ledger(512, &quota), Ledger(512, &quota)};
    std::barrier sync(2);
    bool granted[2]{};
    bool valid[2]{true, true};
    auto compete = [&](int id) {
        for (int i = 0; i < 128; ++i) {
            sync.arrive_and_wait();
            {
                Ticket hold;
                try {
                    hold = ledgers[id].reserve(320);
                } catch (const HostLimit&) {
                }
                granted[id] = hold.bytes() == 320;
                sync.arrive_and_wait();
                valid[id] &= granted[0] != granted[1] && quota.used == 320;
                sync.arrive_and_wait();
            }
            sync.arrive_and_wait();
            if (!granted[id]) {
                auto retry = ledgers[id].reserve(320);
                valid[id] &= retry.bytes() == 320 && quota.used == 320;
            }
        }
    };
    std::thread worker(compete, 1);
    compete(0);
    worker.join();
    CM_CHECK(valid[0] && valid[1] && !quota.used, "shared quota race or lost retry");
    for (auto& ledger : ledgers) {
        auto status = ledger.usage();
        CM_CHECK(status.peak == 320 && !status.live && !status.pending, "reservation leaked");
    }
}

} // namespace

int main() {
    {
        BudgetScope scope;
        owner.data = ::operator new(32);
    }
    check_json_release();
    check_shared_reservations();
    check_reused_address();
    {
        bool refused = false;
        try {
            flow::at_node(flow::Node{}, [] { throw HostLimit(); });
        } catch (const HostLimit&) {
            refused = true;
        }
        CM_CHECK(refused, "node context obscured host quota failure");
    }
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
        remember_progress("compile", "start", 3);
        bool refused = false;
        try {
            auto allocation = ::operator new(512);
            ::operator delete(allocation);
        } catch (const HostLimit& error) {
            std::string_view message(error.what());
            refused = message.find("request=1 stage=compile count=3") != message.npos &&
                      message.find("limit=512 live=80 pending=256 requested=") != message.npos &&
                      message.find("peak=384") != message.npos;
        }
        CM_CHECK(refused, "host limit bypassed");
    }
    for (Bytes bytes : {65, 81, 62400, 65535, 65536, 65537, 83200}) {
        const auto bound = host_allocation_bound(bytes);
        Ledger exact(bound);
        BudgetScope scope({}, exact.reserve(bound), exact);
        auto ptr = ::operator new(bytes);
        auto usage = exact.usage();
        CM_CHECK(usage.live >= bytes && usage.live <= bound && !usage.pending, "buffer preflight");
        ::operator delete(ptr);
        CM_CHECK(!exact.usage().live, "buffer quota retained");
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
            } catch (const HostLimit& error) {
                std::string_view message(error.what());
                refused = message.find("live=0 pending=256 requested=1") != message.npos &&
                          message.find("shared_limit=512 shared_used=512") != message.npos;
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
