#include "ops/registry.hpp"

namespace costmodel::flow {

Registry::Registry() {
    auto install = [this](Schema schema) {
        auto rule = schema.reverse.empty() ? basic_op(schema.name) : boundary_op();
        if (!rule) rule = backbone_op(schema.name);
        auto name = schema.name;
        add(std::move(schema), std::move(rule));
        entries.at(name).builtin = true;
    };
    install({.name = "g",
             .group = "tp",
             .reverse = "g",
             .collective_forward = {"AllGather"},
             .collective_backward = {"AllReduce", "ReduceScatter"}});
    install({.name = "f",
             .group = "tp",
             .reverse = "f",
             .collective_forward = {"AllReduce", "ReduceScatter"},
             .collective_backward = {"AllGather"},
             .accepts_partial = true});
    install({.name = "CopyTP", .group = "tp", .reverse = "copy", .collective_backward = {"AllReduce"}});
    install({.name = "CopyETP",
             .group = "etp",
             .parallel_axis = "etp",
             .reverse = "copy",
             .collective_backward = {"AllReduce"}});
    install({.name = "GatherHeads",
             .options = {{"head", nullptr}},
             .group = "tp",
             .reverse = "heads",
             .collective_forward = {"AllGather"}});
    install({.name = "HeadGrad", .group = "tp", .reverse = "headcopy", .collective_backward = {"AllReduce"}});
    install({.name = "AllGather",
             .options = {{"axis", {"sequence", "feature"}}},
             .group = "tp",
             .reverse = "gather",
             .collective_forward = {"AllGather"}});
    install({.name = "AllReduce",
             .group = "tp",
             .reverse = "reduce",
             .collective_forward = {"AllReduce"},
             .accepts_partial = true});
    install({.name = "ExpertReduce",
             .group = "etp",
             .reverse = "reduce",
             .collective_forward = {"AllReduce"},
             .accepts_partial = true});
    install({.name = "ReduceScatter",
             .options = {{"axis", {"sequence", "feature"}}},
             .group = "tp",
             .reverse = "scatter",
             .collective_forward = {"ReduceScatter"},
             .collective_backward = {"AllGather"},
             .accepts_partial = true});
    install({.name = "SeqShard", .group = "tp", .reverse = "shard", .collective_backward = {"AllGather"}});
    install({.name = "ContextShard",
             .group = "cp",
             .parallel_axis = "cp",
             .reverse = "shard",
             .collective_backward = {"AllGather"}});
    install({.name = "ContextGather",
             .options = {{"axis", {"sequence", "feature"}}},
             .group = "cp",
             .reverse = "gather",
             .collective_forward = {"AllGather"}});
    install({.name = "Ulysses",
             .options = {{"to", {"head", "sequence"}}},
             .group = "cp",
             .reverse = "exchange",
             .collective_forward = {"AllToAll"},
             .collective_backward = {"AllToAll"}});
    install({.name = "SendRecv",
             .options = {{"stage", 0}},
             .group = "pp",
             .parallel_axis = "pp",
             .reverse = "send",
             .collective_forward = {"SendRecv"},
             .collective_backward = {"SendRecv"}});
    install({.name = "NoOp", .group = "tp", .reverse = "identity"});
    const Names column{"column", "replicate", "row"}, row{"row", "replicate", "column"};
    auto linear = [&](std::string name, Names tp = {"replicate", "column", "row"}, bool remat = true) {
        Schema s{.name = name,
                 .options = {{"out", nullptr},
                             {"tp", tp},
                             {"bias", false},
                             {"weight_dtype", {"bf16", "fp16", "fp32", "fp8", "int8", "fp4"}},
                             {"share", ""},
                             {"segments", ""}},
                 .group = "tp"};
        if (remat) s.remat_axis = -1;
        install(std::move(s));
    };
    linear("Linear");
    linear("UpProj", column);
    linear("DownProj", row);
    linear("OutProj", row);
    linear("LMHead");
    for (auto name : {"PatchConv", "MergeConv"}) linear(name, {"replicate", "column", "row"}, false);
    install({.name = "QKV",
             .options = {{"dim", nullptr}, {"tp", {"replicate", "column"}}, {"bias", false}},
             .outputs = {"Q", "K", "V"},
             .remat_axis = -1});
    install({.name = "MatMul", .inputs = {"X", "Z"}});
    install({.name = "Add", .inputs = {"X", "Z"}});
    install({.name = "Mul", .inputs = {"X", "Z"}});
    install({.name = "SiLU"});
    install({.name = "Sigmoid"});
    install({.name = "GELU", .options = {{"approx", {"exact", "tanh"}}}, .estimate = "GELU approximation"});
    install({.name = "Scale", .options = {{"factor", 1.0}}});
    install({.name = "Clamp", .options = {{"limit", nullptr}, {"upper_only", false}}});
    install({.name = "RMSNorm",
             .options = {{"group", 0}, {"affine", {"group", "channel"}}, {"share", ""}},
             .conditional_aux = true});
    install({.name = "LayerNorm"});
    install({.name = "Softmax"});
    install({.name = "GatedNorm", .options = {{"group", nullptr}}, .inputs = {"X", "Gate"}});
    install({.name = "Split", .options = {{"left", nullptr}}, .outputs = {"Left", "Right"}});
    install({.name = "SplitQKV",
             .options = {{"q", nullptr}, {"k", nullptr}, {"v", nullptr}},
             .outputs = {"Q", "K", "V"}});
    install({.name = "SplitAxes", .options = {{"head", nullptr}}, .outputs = {"Left", "Right"}});
    install({.name = "FlattenHeads"});
    install({.name = "JoinAxes", .options = {{"head", nullptr}}, .inputs = {"X", "Z"}});
    install({.name = "Concat", .inputs = {"X", "Z"}});
    install({.name = "Concat3", .inputs = {"X", "Z", "T"}});
    install({.name = "Pack", .inputs = {"X", "Z"}});
    install({.name = "Unpack", .inputs = {"X", "Prefix"}, .outputs = {"Left", "Right"}, .metadata = {1}});
    install({.name = "LastToken"});
    install({.name = "WindowTail", .options = {{"size", nullptr}}});
    install({.name = "PopToken", .outputs = {"First", "Tail"}});
    install({.name = "EmptyPrefix",
             .options = {{"rank", nullptr}},
             .outputs = {"Log", "Embedding"},
             .metadata = {0},
             .fused_backward = true});
    install({.name = "Embedding",
             .options = {{"vocab", nullptr}, {"dim", nullptr}, {"tp", {"replicate", "vocab"}}, {"share", ""}},
             .nondiff = {"X"},
             .remat_axis = 0});
    install({.name = "HashEmbedding",
             .options = {{"rows", nullptr}, {"dim", nullptr}, {"tp", {"replicate", "vocab"}}, {"pad", false}},
             .nondiff = {"X"}});
    install({.name = "NGram", .options = {{"order", nullptr}, {"heads", nullptr}}, .no_grad = true});
    install({.name = "EngramHash",
             .options = {{"order", nullptr}, {"heads", nullptr}},
             .inputs = {"X", "Mask"},
             .outputs = {"A", "B"},
             .no_grad = true});
    install({.name = "ReplaceImages",
             .options = {{"delimiters", 0}},
             .inputs = {"X", "Image", "Mask"},
             .nondiff = {"Mask"}});
    install({.name = "RoPE",
             .options = {
                 {"axes", {"time", "hw", "thw", "mrope"}}, {"dim", 0}, {"inverse", false}, {"heads", 1}}});
    install(
        {.name = "ApplyRoPE",
         .options = {{"axes", {"time", "hw", "thw", "mrope"}}, {"dim", 0}, {"inverse", false}, {"heads", 1}},
         .inputs = {"X", "Pos"},
         .nondiff = {"Pos"}});
    install({.name = "Coordinates", .options = {{"axes", {"time", "hw", "thw", "mrope"}}}, .no_grad = true});
    install({.name = "Quant",
             .options = {{"bits", 8}},
             .estimate = "packed payload without scales, straight-through training gradient"});
    install({.name = "Cast", .options = {{"to", {"fp32", "bf16", "fp16"}}}});
    install({.name = "CastLike", .inputs = {"X", "Like"}, .metadata = {1}});
    install({.name = "PositionAdd", .options = {{"table", nullptr}}});
    install({.name = "DepthConv", .options = {{"kernel", nullptr}, {"dilation", 1}}});
    install({.name = "Conv2D", .options = {{"kernel", nullptr}, {"out", nullptr}}});
    install({.name = "TileSplit", .options = {{"factor", nullptr}}});
    install({.name = "PixelShuffle", .options = {{"factor", nullptr}}});
    install({.name = "TileMerge", .options = {{"factor", nullptr}, {"pad", false}}});
    install({.name = "Select",
             .inputs = {"X", "Indices"},
             .nondiff = {"Indices"},
             .estimate = "compact indices, selected rows only"});
    install({.name = "Sinusoid", .options = {{"dim", nullptr}}, .fused_backward = true});
    install({.name = "Velocity", .options = {{"eps", 0.05}}, .inputs = {"X", "Prediction", "Time"}});
    install({.name = "ExpandHC", .options = {{"streams", nullptr}}});
    install(
        {.name = "InitialMix", .options = {{"streams", nullptr}}, .metadata = {0}, .fused_backward = true});
    install({.name = "HCMixes",
             .options = {{"streams", nullptr}, {"iterations", nullptr}},
             .outputs = {"Pre", "Post", "Matrix"},
             .estimate = "fused HC mixing and fixed Sinkhorn iterations",
             .fused_backward = true});
    install({.name = "HCPre", .inputs = {"X", "Pre"}});
    install({.name = "HCPost", .inputs = {"X", "Residual", "Post", "Matrix"}});
    install({.name = "HCMean", .options = {{"streams", nullptr}}});
    install({.name = "WeightedMean", .options = {{"streams", nullptr}}, .inputs = {"X", "Weight"}});
    install({.name = "Inject", .options = {{"streams", nullptr}}, .inputs = {"X", "Weight"}});
    install({.name = "SignedRootGate",
             .options = {{"streams", nullptr}, {"norm", false}},
             .inputs = {"X", "Key"},
             .fused_backward = true});
    install({.name = "MaskImageGate", .inputs = {"X", "Mask"}, .nondiff = {"Mask"}});
    install({.name = "BranchLinear", .options = {{"streams", nullptr}}});
    install({.name = "BranchAdd", .options = {{"streams", nullptr}}, .inputs = {"X", "Delta"}});
    install({.name = "LogDecay"});
    install({.name = "GatedDeltaRule",
             .options = {{"head", nullptr}},
             .inputs = {"Q", "K", "V", "Decay", "Beta"},
             .estimate = "recurrent fused kernel, per-token approximation",
             .fused_backward = true});
    install({.name = "CompressMean",
             .options = {{"ratio", nullptr}},
             .inputs = {"X", "Pos"},
             .outputs = {"Pooled", "Position"},
             .nondiff = {"Pos"},
             .fused_backward = true});
    install({.name = "SoftmaxPool",
             .options = {{"ratio", nullptr}},
             .inputs = {"X", "Scores"},
             .fused_backward = true});
    install({.name = "IndexScores",
             .options = {{"head", nullptr}},
             .inputs = {"Q", "K"},
             .fused_backward = true});
    install({.name = "WeightedScores",
             .options = {{"head", nullptr}},
             .inputs = {"Q", "K", "Weight"},
             .fused_backward = true});
    install({.name = "CausalMask"});
    install({.name = "CandidateMask", .options = {{"blocks", nullptr}, {"size", nullptr}}, .no_grad = true});
    install({.name = "ApplyMask", .inputs = {"X", "Mask"}, .nondiff = {"Mask"}, .fused_backward = true});
    install({.name = "TopKIndices",
             .options = {{"k", nullptr}},
             .estimate = "one score scan, top-k selection proxy",
             .no_grad = true});
    install({.name = "SelectGroups",
             .options = {{"budget", nullptr}, {"ratio", nullptr}},
             .estimate = "upper bound on selected positions including incomplete block",
             .no_grad = true});
    install(
        {.name = "WindowIndices", .options = {{"size", nullptr}}, .metadata = {0}, .fused_backward = true});
    install({.name = "DraftIndices",
             .options = {{"size", nullptr}},
             .inputs = {"Prefix", "X"},
             .metadata = {0, 1},
             .fused_backward = true});
    install({.name = "SelfAttention",
             .options = {{"head", nullptr}, {"window", 0}, {"causal", true}},
             .inputs = {"Q", "K", "V"},
             .conditional_aux = true});
    install({.name = "FlashAttention",
             .options = {{"head", nullptr}, {"window", 0}, {"causal", true}},
             .inputs = {"Q", "K", "V", "Mask"},
             .nondiff = {"Mask"},
             .optional = {3},
             .estimate = "opaque fused kernel, one pass, implicit mask",
             .conditional_aux = true});
    install({.name = "PackedAttention",
             .options = {{"head", nullptr}, {"window", 0}, {"causal", false}},
             .inputs = {"Q", "K", "V", "QRanges", "KRanges", "Types"},
             .nondiff = {"QRanges", "KRanges", "Types"},
             .estimate = "dense upper bound for variable-length block masks",
             .conditional_aux = true});
    install({.name = "IndexedAttention",
             .options = {{"head", nullptr}, {"budget", nullptr}},
             .inputs = {"Q", "K", "V", "Index"},
             .nondiff = {"Index"},
             .estimate = "selected token upper bound",
             .conditional_aux = true});
    install({.name = "SparseAttention",
             .options = {{"head", nullptr}},
             .inputs = {"Q", "KV", "Index"},
             .nondiff = {"Index"},
             .estimate = "all selected positions valid, KV payload read once",
             .conditional_aux = true});
    install({.name = "GroupLinear", .options = {{"groups", nullptr}, {"rank", nullptr}}});
    install({.name = "Sample", .no_grad = true, .requires_rng = true});
    install({.name = "NoiseTokens", .options = {{"size", nullptr}, {"token", nullptr}}, .no_grad = true});
    install({.name = "TextMask", .metadata = {0}, .fused_backward = true});
    install({.name = "Router",
             .options = {{"experts", nullptr},
                         {"top", nullptr},
                         {"score", {"softmax", "sqrtsoftplus"}},
                         {"scale", 1.0}},
             .outputs = {"Weights", "Ids"},
             .estimate = "fused score, selection and normalization"});
    install({.name = "ImageRouter",
             .options = {{"experts", nullptr},
                         {"top", nullptr},
                         {"score", {"softmax", "sqrtsoftplus"}},
                         {"scale", 1.0}},
             .inputs = {"X", "Mask"},
             .outputs = {"Weights", "Ids"},
             .nondiff = {"Mask"},
             .estimate = "fused score, selection and normalization"});
    install({.name = "Dispatch",
             .options = {{"experts", nullptr}},
             .inputs = {"X", "Weights", "Ids"},
             .outputs = {"Tokens", "P", "Route"},
             .nondiff = {"Ids"},
             .group = "ep",
             .parallel_axis = "ep",
             .estimate = "balanced expert traffic, uniform peer destinations",
             .collective_forward = {"AllToAll"},
             .collective_backward = {"AllToAll"},
             .gather_group = "etp"});
    install({.name = "Combine",
             .options = {{"top", nullptr}},
             .inputs = {"X", "Route"},
             .nondiff = {"Route"},
             .group = "ep",
             .estimate = "balanced expert traffic, uniform peer destinations",
             .collective_forward = {"AllToAll"},
             .collective_backward = {"AllToAll"},
             .gather_group = "etp"});
    install({.name = "GroupedLinear",
             .options = {{"out", nullptr},
                         {"experts", nullptr},
                         {"weight_dtype", {"bf16", "fp4", "fp8"}},
                         {"tp", {"column", "row"}},
                         {"segments", ""}},
             .inputs = {"X", "Route"},
             .nondiff = {"Route"},
             .estimate = "balanced grouped GEMM, active expert weights read once, no padding"});
}

} // namespace costmodel::flow
