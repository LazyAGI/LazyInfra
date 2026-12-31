#include "ops/backbone/attention.hpp"
#include "ops/backbone/embedding.hpp"
#include "ops/backbone/experts.hpp"
#include "ops/backbone/indexing.hpp"
#include "ops/backbone/streams.hpp"
#include "ops/backbone/vision.hpp"
#include "ops/basic/elementwise.hpp"

namespace costmodel::flow {

std::shared_ptr<Op> backbone_op(const std::string& name) {
    using namespace backbone;
    static const std::map<std::string, std::shared_ptr<Op>> rules{
        {"Embedding", std::make_shared<Embedding>()},
        {"HashEmbedding", std::make_shared<Embedding>()},
        {"NGram", std::make_shared<NGram>()},
        {"EngramHash", std::make_shared<NGram>()},
        {"RoPE", std::make_shared<RoPE>()},
        {"ApplyRoPE", std::make_shared<RoPE>()},
        {"Coordinates", std::make_shared<Elementwise>(4)},
        {"Quant", std::make_shared<Quant>()},
        {"Cast", std::make_shared<Cast>()},
        {"CastLike", std::make_shared<Cast>()},
        {"PositionAdd", std::make_shared<PositionAdd>()},
        {"Sinusoid", std::make_shared<Sinusoid>()},

        {"ReplaceImages", std::make_shared<ReplaceImages>()},
        {"DepthConv", std::make_shared<DepthConv>()},
        {"Conv2D", std::make_shared<Conv2D>()},
        {"TileSplit", std::make_shared<Tile>()},
        {"PixelShuffle", std::make_shared<Tile>()},
        {"TileMerge", std::make_shared<Tile>()},
        {"Select", std::make_shared<Select>()},
        {"Velocity", std::make_shared<Velocity>()},

        {"ExpandHC", std::make_shared<ExpandHC>()},
        {"InitialMix", std::make_shared<InitialMix>()},
        {"HCMixes", std::make_shared<HCMixes>()},
        {"HCPre", std::make_shared<WeightedPair>()},
        {"HCPost", std::make_shared<HCPost>()},
        {"HCMean", std::make_shared<HCMean>()},
        {"WeightedMean", std::make_shared<WeightedPair>()},
        {"Inject", std::make_shared<WeightedPair>()},
        {"SignedRootGate", std::make_shared<SignedRootGate>()},
        {"MaskImageGate", std::make_shared<MaskImageGate>()},
        {"BranchLinear", std::make_shared<BranchLinear>()},
        {"BranchAdd", std::make_shared<BranchAdd>()},

        {"LogDecay", std::make_shared<LogDecay>()},
        {"GatedDeltaRule", std::make_shared<GatedDeltaRule>()},
        {"CompressMean", std::make_shared<CompressMean>()},
        {"SoftmaxPool", std::make_shared<SoftmaxPool>()},
        {"IndexScores", std::make_shared<IndexScores>()},
        {"WeightedScores", std::make_shared<IndexScores>()},
        {"CausalMask", std::make_shared<Elementwise>()},
        {"CandidateMask", std::make_shared<CandidateMask>()},
        {"ApplyMask", std::make_shared<ApplyMask>()},
        {"TopKIndices", std::make_shared<TopKIndices>()},
        {"SelectGroups", std::make_shared<TopKIndices>()},
        {"WindowIndices", std::make_shared<WindowIndices>()},
        {"DraftIndices", std::make_shared<WindowIndices>()},
        {"SelfAttention", std::make_shared<Attention>()},
        {"FlashAttention", std::make_shared<Attention>()},
        {"PackedAttention", std::make_shared<Attention>()},
        {"IndexedAttention", std::make_shared<Attention>()},
        {"SparseAttention", std::make_shared<Attention>()},
        {"GroupLinear", std::make_shared<GroupLinear>()},
        {"Sample", std::make_shared<Sample>()},
        {"NoiseTokens", std::make_shared<NoiseTokens>()},
        {"TextMask", std::make_shared<TextMask>()},

        {"Router", std::make_shared<Router>()},
        {"ImageRouter", std::make_shared<Router>()},
        {"Dispatch", std::make_shared<Dispatch>()},
        {"Combine", std::make_shared<Combine>()},
        {"GroupedLinear", std::make_shared<GroupedLinear>()},
    };
    auto it = rules.find(name);
    return it == rules.end() ? nullptr : it->second;
}

}  // namespace costmodel::flow
