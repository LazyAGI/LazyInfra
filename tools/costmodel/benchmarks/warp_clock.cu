// Compare independent accumulator counts at fixed FFMA work per lane.
// The per-warp timestamps are sampled separately from throughput.
#include <cuda_runtime.h>

template <int Chains>
__global__ void chains(float* result, unsigned long long* samples, int steps, float alpha) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    float accum[Chains];
    #pragma unroll
    for (int i = 0; i < Chains; ++i)
        accum[i] = float(i);

    const auto begin = clock64();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const int lane = i % Chains;
            asm volatile("fma.rn.f32 %0,%0,%1,%1;" : "+f"(accum[lane]) : "f"(alpha));
        }
    }
    const auto end = clock64();
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < Chains; ++i)
        total += accum[i];
    result[id] = total;
    if ((threadIdx.x & 31) == 0)
        samples[id / 32] = end - begin;
}

extern "C" int run(float* result, unsigned long long* samples, int blocks, int threads, int steps,
                   int count, cudaStream_t stream) {
    switch (count) {
        case 1: chains<1><<<blocks, threads, 0, stream>>>(result, samples, steps, 1.f); break;
        case 2: chains<2><<<blocks, threads, 0, stream>>>(result, samples, steps, 1.f); break;
        case 4: chains<4><<<blocks, threads, 0, stream>>>(result, samples, steps, 1.f); break;
        case 8: chains<8><<<blocks, threads, 0, stream>>>(result, samples, steps, 1.f); break;
        default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
