#pragma once

#include <limits>
#include <string>
#include <vector>

#include "ir/model.hpp"
#include "common/length_reads.hpp"
#include "common/types.hpp"

namespace costmodel {

// Explicit sequence axes take precedence over symbolic tokens and companion image inputs.
template <bool infer_unbatched = false>
inline std::optional<std::pair<Index, Index>> token_capacity(const flow::Json& inputs,
                                                             const flow::Json& symbols) {
    std::optional<std::pair<Index, Index>> size;
    int best = -1;
    for (const auto& spec : inputs) {
        const auto& dims = spec.at("shape");
        auto [batch, seq] = flow::input_axes(spec);
        // Direct capacity queries historically infer [T,H] for a floating activation.
        // Request assembly uses explicit axes or the operator's actual input ports.
        if (infer_unbatched && seq < 0 && dims.size() == 2 && !spec.contains("sequence_axis") &&
            !spec.contains("batch_axis") && !std::ranges::any_of(dims, flow::json_text::equal_to("B")) &&
            flow::floating(spec.value("dtype", "bf16"))) {
            batch = -1;
            seq = 0;
        }
        if (seq < 0 && !spec.contains("sequence_axis")) continue;
        int priority = spec.contains("sequence_axis")
                           ? 2 : int(std::ranges::any_of(dims, flow::json_text::equal_to("S")));
        if (priority < best) continue;
        const auto shape = flow::read_shape(dims, symbols);
        std::pair<Index, Index> current{batch < 0 ? 1 : shape.at(batch), seq < 0 ? 1 : shape.at(seq)};
        if (priority > best) size = current;
        else if (size != current) size.reset();
        best = priority;
    }
    return size;
}

inline Index token_count(const std::vector<Index>& lengths) {
    Index total = 0;
    for (auto length : lengths) {
        CM_CHECK(length && length <= std::numeric_limits<Index>::max() - total, "invalid sequence length");
        total += length;
    }
    return total;
}

struct Microbatch {
    std::vector<Index> sequence_lengths;
    Index effective_tokens = token_count(sequence_lengths);
    flow::Json inputs = flow::Json::object(), symbols = flow::Json::object();
    std::string format = "Padded";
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
            CM_CHECK(m.format == "Padded" || m.format == "Packed", "unknown microbatch format ", m.format);
            const auto total = token_count(m.sequence_lengths);
            LengthReads::add("walk", m.sequence_lengths.size());
            if (m.format == "Padded") {
                if (auto capacity = token_capacity(m.inputs, m.symbols)) {
                    CM_CHECK(m.sequence_lengths.size() == capacity->first &&
                                 std::ranges::max(m.sequence_lengths) <= capacity->second,
                             "sequence lengths exceed input dimensions");
                    LengthReads::add("walk", m.sequence_lengths.size());
                }
                CM_CHECK(m.effective_tokens <= total, "invalid effective_tokens");
            }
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
