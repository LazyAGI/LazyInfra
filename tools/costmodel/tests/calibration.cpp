#include "hardware/calibration.hpp"

using namespace costmodel;

int main() {
    const Exact bandwidth = (Exact(boost::multiprecision::cpp_int(1) << 70) + 1) / 17;
    HardwareModel input;
    for (auto id : {"a", "b", "c"})
        input.devices.push_back({id, std::nullopt, 0, 1, {{"fma", 8}}, 1});
    input.links = {{"a", "b", "uplink", bandwidth, Exact(1) / 3},
                   {"a", "c", "uplink", bandwidth, Exact(2) / 3},
                   {"a", "b", "uplink", bandwidth, 1}};
    const MeasuredCalibrator measured;
    const Calibrator& calibrator = measured;
    const Measurement sample{"b", "fma", std::numeric_limits<Index>::max(), Exact(1) / 7};
    Hardware output = std::make_shared<HardwareModel>(calibrator.calibrate(input, {&sample, 1}));
    CM_CHECK(output->devices[1].ops_per_ns.at("fma") == Exact(sample.units) * 7);
    CM_CHECK(input.devices[1].ops_per_ns.at("fma") == 8);
    CM_CHECK(output->links == input.links);
    auto validation = inspect(input, false);
    CM_CHECK(!validation.model && validation.links.empty());
    auto index = index_hardware(output);
    CM_CHECK(index.bandwidth.size() == 1 && index.bandwidth.at("uplink") == bandwidth);
    CM_CHECK(index.links.at({"a", "b"}) == std::vector<size_t>({0, 2}));
    CM_CHECK(index.links.at({"a", "c"}) == std::vector<size_t>({1}));
    CM_CHECK(route(index, "a", "b", 1) == &output->links[0]);
    CM_CHECK(!route(index, "b", "a", 1));
    CM_CHECK(same_hardware(output, index.model));
    auto borrowed = index_hardware(*output);
    CM_CHECK(!same_hardware(output, borrowed.model));
    CM_CHECK(!same_hardware(output, Hardware(std::make_shared<int>(1), output.get())));
    CM_CHECK(!same_hardware(borrowed.model, borrowed.model));
    CM_CHECK(!same_hardware({}, {}));
    CM_CHECK(!same_hardware(output, Hardware(output, &input)));
    bool rejected = false;
    try {
        index_hardware(borrowed.model);
    } catch (const flow::Error&) {
        rejected = true;
    }
    CM_CHECK(rejected);

    Ledger ledger(1);
    bool exhausted = false;
    try {
        BudgetScope scope({}, {}, ledger);
        calibrator.calibrate(input, {});
    } catch (const HostLimit&) {
        exhausted = true;
    }
    CM_CHECK(exhausted && !ledger.usage().live && !ledger.usage().pending);
    CM_CHECK(calibrator.calibrate(input, {}) == input);
}
