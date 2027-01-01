#include <nlohmann/json.hpp>
#include <string_view>

// A consumer may instantiate the library comparison in its own header or PCH.
static bool training(const nlohmann::json& mode) { return mode == "train"; }

#include "common/spec.hpp"

int main() {
    using namespace nlohmann;
    const costmodel::flow::Json mode = "train";
    std::string_view label = "train";
    return !(training(mode) && mode == "train" && "train" == mode && mode != "eval" && label == "train");
}
