"""Isolate Transformer Engine RMSNorm and its parameter-gradient reduction.

Requires PyTorch with CUDAGraph(keep_graph=True) and cuda-python. The
partitioned graph is restricted to a validated main + finalizer pair. A
complete backward call seeds the partials before the main node is disabled.
No profiler is attached to the timing path.
"""

import argparse

import torch
from cuda.bindings import driver
import transformer_engine
from transformer_engine.pytorch.constants import TE_DType
from transformer_engine_torch import rmsnorm_fwd, rmsnorm_bwd
from measure import experiment, measure, emit


def checked(result):
    status, *outputs = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(status)
    if len(outputs) == 1:
        return outputs[0]
    return tuple(outputs)


def split_backward(name, backward, args, shape):
    for _ in range(5):
        backward()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        partials = backward()
    graph.instantiate()
    graph.replay()
    torch.cuda.synchronize()
    expected = tuple(t.clone() for t in partials)
    template = driver.CUgraph(graph.raw_cuda_graph())
    instance = driver.CUgraphExec(graph.raw_cuda_graph_exec())
    nodes, size = checked(driver.cuGraphGetNodes(template, 8))
    if size != 2:
        emit(skipped=name, nodes=size, shape=shape)
        return
    operations = {}
    for node in nodes[:size]:
        if checked(driver.cuGraphNodeGetType(node)) != driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            raise ValueError("unexpected dependency in backward graph")
        params = checked(driver.cuGraphKernelNodeGetParams(node))
        symbol = checked(driver.cuFuncGetName(params.func)).decode()
        if "rmsnorm_bwd" not in symbol:
            emit(skipped=name, symbol=symbol, shape=shape)
            return
        key = "final" if "finalize" in symbol else "main"
        operations[key] = node
        emit(
            operation=key,
            shape=shape,
            symbol=symbol,
            grid=params.gridDimX,
            block=[params.blockDimX, params.blockDimY, params.blockDimZ],
        )
    if set(operations) != {"main", "final"}:
        raise RuntimeError("unexpected RMSNorm derivative")
    for selected in ("final", "main"):
        for key, node in operations.items():
            checked(driver.cuGraphNodeSetEnabled(instance, node, int(key == selected)))
        # Runs the pre-instantiated graph. Do not nest graph capture.
        measure(name + "." + selected, graph.replay, args, graph=False, shape=shape, repeats=64)
        for value, target in zip(partials, expected):
            torch.testing.assert_close(value, target, atol=0, rtol=0)


def run(args, rows, width):
    scale = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    shape = (rows, width)
    data = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gradient = torch.randn_like(data)

    def forward():
        return rmsnorm_fwd(data, scale, 1e-6, None, None, TE_DType[data.dtype], 0, False)

    value, _, stats = forward()

    def backward():
        return rmsnorm_bwd(gradient, data, stats, scale, 0, False)

    reference = data.detach().float().requires_grad_()
    weights = scale.detach().float().requires_grad_()
    result = torch.nn.functional.rms_norm(reference, (width,), weights, eps=1e-6)
    gradients = torch.autograd.grad(result, (reference, weights), gradient.float())
    errors = [
        float((a.float().detach() - b.detach()).norm() / b.detach().norm())
        for a, b in zip((value, *backward()), (result, *gradients))
    ]
    emit(shape=shape, relative=errors)
    if max(errors) > 0.02:
        raise RuntimeError(errors)
    name = f"rmsnorm.{rows}.{width}"
    measure(name + ".forward", forward, args, shape=shape)
    measure(name + ".backward", backward, args, shape=shape)
    if args.separate:
        split_backward(name, backward, args, shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--target-ms", type=float, default=2.5)
    parser.add_argument("--rows", nargs="+", type=int, default=[1024, 4096, 8192, 32768, 131072])
    parser.add_argument("--width", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--separate", action="store_true")
    options = parser.parse_args()
    with experiment(options):
        emit(transformer_engine=transformer_engine.__version__)
        for dim in options.width:
            for count in options.rows:
                run(options, count, dim)
