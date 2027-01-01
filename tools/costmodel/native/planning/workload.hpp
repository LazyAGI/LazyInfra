#pragma once

#include <limits>
#include <string>
#include <vector>

#include "ir/model.hpp"
#include "common/length_reads.hpp"
#include "common/types.hpp"

namespace costmodel {

// Prefer the symbolic token modality over e.g. a simultaneous image input.
// A rank-2 floating activation is [T,H] unless B or S identifies a batch.
inline std::optional<std::pair<Index, Index>> token_capacity(const flow::Json& inputs,
                                                             const flow::Json& symbols) {
    using flow::json_text::operator==;
    std::optional<std::pair<Index, Index>> size;
    int best = -1;
    for (auto& spec : inputs) {
        const auto& dims = spec.at("shape");
        if (dims.empty()) continue;
        auto symbol = std::find_if(dims.begin(), dims.end(), flow::json_text::equal_to("S"));
        bool symbolic = symbol != dims.end();
        bool batch = spec.value("batch", true);
        int priority = 2 * int(batch) + int(symbolic);
        if (priority < best) continue;
        auto shape = flow::read_shape(dims, symbols);
        bool batched = batch && (dims.size() >= 3 ||
                                 (dims.size() == 2 && (dims[0] == "B" || dims[1] == "S" ||
                                                       !flow::floating(spec.value("dtype", "bf16")))));
        auto axis = symbolic ? symbol - dims.begin() : int(batched);
        std::pair<Index, Index> current{batched ? shape[0] : 1, shape.at(axis)};
        if (priority > best)
            size = current;
        else if (size != current)
            size.reset();
        best = priority;
    }
    return size;
}

struct Microbatch {
    std::vector<Index> sequence_lengths;
    Index effective_tokens;
    flow::Json inputs = flow::Json::object(), symbols = flow::Json::object();
    bool operator==(const Microbatch&) const = default;
};

struct Workload {
    std::string workload_id;
    std::vector<Microbatch> microbatches;
    bool operator==(const Workload&) const = default;

    std::vector<flow::LogicalInput> logical_inputs() const {
        tokens_per_step();
        std::vector<flow::LogicalInput> result;
        for (const auto& m : microbatches) {
            CM_CHECK(!m.sequence_lengths.empty(), "missing sequence lengths");
            if (auto capacity = token_capacity(m.inputs, m.symbols)) {
                CM_CHECK(m.sequence_lengths.size() == capacity->first &&
                             *std::max_element(m.sequence_lengths.begin(), m.sequence_lengths.end()) <=
                                 capacity->second,
                         "sequence lengths exceed input dimensions");
                LengthReads::add("walk", m.sequence_lengths.size());
            }
            Index total = 0;
            for (auto length : m.sequence_lengths) {
                CM_CHECK(length && length <= std::numeric_limits<Index>::max() - total,
                         "invalid sequence length");
                total += length;
            }
            LengthReads::add("walk", m.sequence_lengths.size());
            CM_CHECK(m.effective_tokens <= total, "invalid effective_tokens");
            result.push_back({m.inputs, m.symbols});
        }
        return result;
    }

    Index tokens_per_step() const {
        Index total = 0;
        for (const auto& batch : microbatches) {
            CM_CHECK(batch.effective_tokens <= std::numeric_limits<Index>::max() - total,
                     "step token count overflow");
            total += batch.effective_tokens;
        }
        return total;
    }
};

}  // namespace costmodel
