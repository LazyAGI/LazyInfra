#pragma once

#include "common/budget.hpp"
#include "hardware/index.hpp"
#include "progress.hpp"

#include <string_view>
#include <system_error>

namespace costmodel {
namespace calibration {

struct Observation {
    Exact rate;
    size_t first;
};

inline std::string sample_name(const Measurement& m) {
    return hardware_name(m.resource_id) + " " + hardware_name(m.operation);
}

inline bool completed_block(size_t done, size_t count) {
    return done == count || done % 1024 == 0;
}

inline void report_block(const char* stage, size_t done, bool cache) {
    prediction::progress(stage, "block", done, cache);
    if (int error = prediction::progress_error.exchange(0))
        throw std::system_error(error, std::generic_category(), "progress write failed");
}

// The Python snapshot already owns its records. Read them in the same order
// as a native span without copying all the strings and large fractions.
template<class Read>
HardwareModel measure(const HardwareModel& spec, size_t count, Read read, bool cache = false) {
    std::optional<BudgetScope> local;
    if (!BudgetScope::current()) local.emplace();
    auto index = inspect(spec, false);
    // Borrow the immutable specification's operation name even for repeated samples.
    std::map<std::pair<size_t, std::string_view>, Observation> updates;
    for (size_t i = 0; i < count; ++i) {
        const Measurement& m = read(i);
        auto device = index.by_id.find(m.resource_id);
        CM_CHECK(device != index.by_id.end(),
                 "measurements[", i, "] unknown device ", sample_name(m));
        const auto& rates = spec.devices[device->second].ops_per_ns;
        auto operation = rates.find(m.operation);
        CM_CHECK(operation != rates.end(),
                 "measurements[", i, "] unknown operation ", sample_name(m));
        CM_CHECK(m.units && m.elapsed_ns > 0, "measurements[", i, "] ", sample_name(m),
                 " units and elapsed_ns must be positive");

        Exact rate = Exact(m.units) / m.elapsed_ns;
        auto [prior, first] = updates.try_emplace({device->second, operation->first}, std::move(rate), i);
        CM_CHECK(first || prior->second.rate == rate, "measurements[", i, "] ", sample_name(m),
                 " conflicts with measurements[", prior->second.first, "]");
        if (completed_block(i + 1, count)) report_block("calibrate_group", i + 1, cache);
    }
    HardwareModel result = spec;
    for (auto& [key, observation] : updates)
        result.devices.at(key.first).ops_per_ns.at(std::string(key.second)) = std::move(observation.rate);
    return result;
}

} // namespace calibration

struct MeasuredCalibrator final : HardwareCalibrator {
    HardwareModel calibrate(const HardwareModel& specification,
                            std::span<const Measurement> measurements) const override {
        return calibration::measure(specification, measurements.size(),
                                    [&](size_t i) -> const Measurement& { return measurements[i]; });
    }
};

} // namespace costmodel
