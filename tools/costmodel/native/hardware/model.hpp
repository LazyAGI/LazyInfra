#pragma once

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/types.hpp"

namespace costmodel {

struct Device {
    std::string device_id;
    std::optional<std::string> nvlink_domain;
    Bytes available_bytes;
    Index sm_count;
    std::map<std::string, Exact> ops_per_ns;
    Exact hbm_bytes_per_ns;
    bool operator==(const Device&) const = default;
};

struct Link {
    std::string source, destination;
    std::string resource_id;  // Contending routes share this physical link.
    Exact bytes_per_ns;
    TimeNs latency_ns;
    bool operator==(const Link&) const = default;
};

struct HardwareModel {
    std::vector<Device> devices;
    std::vector<Link> links;
    bool mock = false;
    bool operator==(const HardwareModel&) const = default;
};

struct Measurement {
    std::string resource_id, operation;
    Index units;
    TimeNs elapsed_ns;
    bool operator==(const Measurement&) const = default;
};

struct HardwareCalibrator {
    virtual ~HardwareCalibrator() = default;
    virtual HardwareModel calibrate(const HardwareModel& specification,
                                    std::span<const Measurement> measurements) const = 0;
};

using Calibrator = HardwareCalibrator;

}  // namespace costmodel
