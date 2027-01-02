#include "search/search.hpp"

#include <charconv>
#include <numeric>

namespace costmodel::search {
namespace {

Int product(Int a, Int b) {
    Big n = Big(a) * b;
    CM_CHECK(n > 0 && n <= std::numeric_limits<Int>::max(), "mesh size overflow ", a, " * ", b);
    return n.convert_to<Int>();
}

struct Degrees {
    vector<Int> tp, dp, fsdp, ep, etp, cp, pp, gtp;

    explicit Degrees(const SearchConstraints& c) {
        CM_CHECK(c.state_bytes_per_parameter >= 0, "negative state_bytes_per_parameter");
        const std::map<string, vector<Int>*> axes{
            {"tp", &tp}, {"dp", &dp}, {"fsdp", &fsdp}, {"ep", &ep},
            {"etp", &etp}, {"cp", &cp}, {"pp", &pp}, {"gtp", &gtp}};
        for (auto& name : c.domain_local_axes)
            CM_CHECK(axes.contains(name) || name == "replica" || name == "gtp_remat" ||
                         name == "expert_replica", "unknown domain axis ", name);
        for (auto& [name, raw] : c.allowed_degrees) {
            CM_CHECK(axes.contains(name) && !raw.empty(), "unknown or empty degree axis ", name);
            auto& values = *axes.at(name);
            values.reserve(raw.size());
            for (auto value : raw) {
                CM_CHECK(value && value <= Index(std::numeric_limits<Int>::max()),
                         "invalid ", name, " degree ", value);
                values.push_back(Int(value));
            }
            if (!std::ranges::is_sorted(values)) std::ranges::sort(values);
            values.erase(std::unique(values.begin(), values.end()), values.end());
        }
        for (auto* values : {&tp, &fsdp, &ep, &etp, &cp, &pp})
            if (values->empty()) values->push_back(1);
    }
};

struct DpRow {
    enum Mode { empty, single, sparse, scan } mode = empty;
    size_t first = 0;
    vector<size_t> rest;
};

// Sparse compatibility lists are an optional enumeration index, independent
// of the physical cost cache. A dense row only needs its first matching index.
class Compatible {
    const vector<Int>& dp;
    std::unordered_map<Int, DpRow> rows;
    DpRow temporary;
    Bytes available;
    Index& checks;

    DpRow make(Int inner, bool store) {
        DpRow row;
        if (dp.empty()) {
            row.mode = DpRow::single;
            return row;
        }
        const auto threshold = dp.size() / 64 + (dp.size() % 64 != 0);
        for (size_t j = 0; j < dp.size(); ++j) {
            ++checks;
            if (dp[j] % inner) continue;
            if (row.mode == DpRow::empty) {
                row.first = j;
                row.mode = store ? DpRow::sparse : DpRow::scan;
                if (!store) break;
                continue;
            }
            if (row.rest.size() + 1 >= threshold || available < sizeof(j)) {
                row.mode = DpRow::scan;
            } else {
                try {
                    row.rest.push_back(j);
                    available -= sizeof(j);
                } catch (const HostLimit&) {
                    row.mode = DpRow::scan;
                }
            }
            if (row.mode == DpRow::scan) {
                available += row.rest.size() * sizeof(j);
                vector<size_t>().swap(row.rest);
                break;
            }
        }
        return row;
    }

  public:
    Compatible(const vector<Int>& dp, Index& checks) : dp(dp), checks(checks) {
        auto usage = active_ledger().usage();
        available = (usage.limit - usage.live - usage.pending) / 16;
    }

    const DpRow& get(Int inner) {
        if (auto it = rows.find(inner); it != rows.end()) return it->second;
        if (dp.empty() || available < sizeof(DpRow)) return temporary = make(inner, false);
        try {
            auto& row = rows[inner];
            available -= sizeof(DpRow);
            return row = make(inner, true);
        } catch (const HostLimit&) {
            rows.erase(inner);
            available = 0;
            return temporary = make(inner, false);
        }
    }

    void each(const DpRow& row, Int inner, auto emit) {
        if (row.mode == DpRow::single) return emit(inner);
        emit(dp[row.first]);
        if (row.mode == DpRow::sparse) {
            for (auto j : row.rest) emit(dp[j]);
        } else {
            for (size_t j = row.first + 1; j < dp.size(); ++j) {
                ++checks;
                if (dp[j] % inner == 0) emit(dp[j]);
            }
        }
    }
};

void aligned(const Degrees& v, Int t, bool tight, Index& checks, auto visit) {
    if (tight || v.gtp.empty()) {
        visit(t);
        return;
    }
    Int upper = v.gtp.back();
    if (!v.dp.empty() && Big(t) * v.dp.back() < upper) upper = t * v.dp.back();
    auto end = v.gtp.end();
    auto it = std::lower_bound(v.gtp.begin(), end, t);
    while (it != end && *it <= upper) {
        ++checks;
        Int g = *it++, rem = g % t;
        if (!rem) {
            if (!visit(g)) break;
        } else {
            Int delta = t - rem;
            if (delta > upper - g) break;
            Int next = g + delta;
            if (it != end && *it < next) it = std::lower_bound(it + 1, end, next);
        }
    }
}

void expand_tail(const Degrees& v, Mesh m, std::span<const Int> experts,
                 const std::function<void(Mesh)>& emit) {
    auto base = product(m.tp, m.dp);
    for (auto e : experts) {
        m.etp = e;
        for (auto a : v.ep) {
            m.ep = a;
            auto n = product(base, a);
            for (auto b : v.cp) {
                m.cp = b;
                auto k = product(n, b);
                for (auto p : v.pp) {
                    product(k, p);
                    m.pp = p;
                    m.check();
                    emit(m);
                }
            }
        }
    }
}

} // namespace

void enumerate(const SearchConstraints& c, Prediction& report, const std::function<void(Mesh)>& emit) {
    Degrees v(c);
    if (v.etp.front() > v.tp.back()) return;
    Compatible table(v.dp, report.calls["search_dp_checks"]);
    auto& gtp_checks = report.calls["search_gtp_checks"];
    auto& visits = report.calls["search_dp_visits"];
    std::optional<vector<Int>> fsdp;
    auto same = [&]() -> const vector<Int>& {
        if (!fsdp) {
            fsdp.emplace();
            for (auto f : v.fsdp)
                if (table.get(f).mode != DpRow::empty) fsdp->push_back(f);
        }
        return *fsdp;
    };
    bool tight = v.fsdp.front() > 1 || (!v.dp.empty() && v.dp.back() == 1);
    if (tight && same().empty()) return;
    if (!v.gtp.empty()) {
        if (tight) {
            vector<Int> common;
            std::ranges::set_intersection(v.tp, v.gtp, std::back_inserter(common));
            v.tp.swap(common);
        } else {
            Int divisor = 0;
            for (Int t : v.tp) divisor = std::gcd(divisor, t);
            if (divisor > 1) std::erase_if(v.gtp, [=](Int g) { return g % divisor != 0; });
            if (v.gtp.empty()) return;
        }
    }
    Mesh m;
    for (Int t : v.tp) {
        m.tp = t;
        vector<Int> experts;
        aligned(v, t, tight, gtp_checks, [&](Int g) {
            m.gtp = g;
            const Int one = 1;
            auto options = g == t ? std::span<const Int>(same()) : std::span<const Int>(&one, 1);
            for (Int f : options) {
                m.fsdp = f;
                Int inner = m.inner();
                const auto& row = table.get(inner);
                if (row.mode == DpRow::empty) continue;
                if (experts.empty()) {
                    for (Int e : v.etp) {
                        if (e > t) break;
                        if (t % e == 0) experts.push_back(e);
                    }
                    if (experts.empty()) return false;
                }
                table.each(row, inner, [&](Int d) {
                    ++visits;
                    m.dp = d;
                    expand_tail(v, m, experts, emit);
                });
            }
            return true;
        });
    }
}

string mesh_id(const Mesh& m) {
    char buffer[256] = "mesh";
    char* end = buffer + 4;
    for (Int value : {m.tp, m.dp, m.zero, m.fsdp, m.ep, m.etp, m.cp, m.pp, m.gtp, m.gtp_alignment, Int(m.sp)}) {
        *end++ = '/';
        auto result = std::to_chars(end, std::end(buffer), value);
        CM_CHECK(result.ec == std::errc{}, "mesh id overflow");
        end = result.ptr;
    }
    return string(buffer, end);
}

size_t checked_world(const Mesh& m) {
    for (Int degree : {m.tp, m.dp, m.fsdp, m.ep, m.etp, m.cp, m.pp, m.gtp})
        CM_CHECK(degree > 0, "nonpositive mesh dimension");
    CM_CHECK(m.gtp % m.tp == 0 && m.dp % m.inner() == 0, "invalid mesh grouping");
    Int data = product(m.dp, m.ep);
    Int world = product(product(product(m.tp, m.cp), data), m.pp);
    CM_CHECK(std::in_range<size_t>(world), "world size overflow");
    m.check();
    auto description = m.groups();
    auto& coordinates = description.at("coordinates");
    Int stride = 1;
    auto check = [&](const string& name, Int degree) {
        auto& axis = coordinates.at(name);
        CM_CHECK(axis.at("degree") == degree && axis.at("stride") == stride,
                 "invalid ", name, " coordinate");
        stride = product(stride, degree);
    };
    check("tp", m.tp);
    if (m.inner() > 1) check(m.weight_group(), m.inner());
    check("cp", m.cp);
    check("ep", m.ep);
    check(m.inner() == 1 ? "dp" : "replica", m.dp / m.inner());
    check("pp", m.pp);
    CM_CHECK(world == stride && description.at("world_size") == world &&
                 description.at("data_degree") == data, "invalid mesh world size");
    return size_t(world);
}

} // namespace costmodel::search
