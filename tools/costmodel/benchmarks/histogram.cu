// Read the same uint16 stream in one or more independent dependency chains.
// The sentinel is outside the generated alphabet. Its data dependency
// prevents the compiler from prefetching past the next group of loads.
#include <cuda_runtime.h>
#include <cstdint>

template <int ILP>
__global__ void histogram(const uint16_t* inputs, int32_t* counts, int steps) {
    __shared__ int bins[256];
    const int lane = threadIdx.x;
    bins[lane] = 0;
    __syncthreads();

    const auto base = inputs + size_t(blockIdx.x) * 256 * steps;
    int pos = lane;
    for (int i = 0; i < steps; i += ILP) {
        uint16_t data[ILP];
        #pragma unroll
        for (int j = 0; j < ILP; ++j)
            data[j] = base[pos + j * 256];

        #pragma unroll
        for (int j = 0; j < ILP; ++j) {
            atomicAdd(&bins[data[j] & 255], 1);
            pos += 256 - (data[j] == 65535);
        }
    }
    __syncthreads();
    counts[blockIdx.x * 256 + lane] = bins[lane];
}

extern "C" int launch(const uint16_t* x, int32_t* y, int grid, int steps, int ilp, cudaStream_t stream) {
    if (grid < 1 || steps <= 0 || steps % 8 != 0) return cudaErrorInvalidValue;
    switch (ilp) {
        case 1: histogram<1><<<grid, 256, 0, stream>>>(x, y, steps); break;
        case 4: histogram<4><<<grid, 256, 0, stream>>>(x, y, steps); break;
        case 8: histogram<8><<<grid, 256, 0, stream>>>(x, y, steps); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Same instruction width and active mask. Only the number of distinct
// addresses touched by a warp changes between runs. Do not fold broadcasts.
template <int Width>
__global__ void shared_reads(unsigned* output, const unsigned* offsets, int steps) {
    __shared__ __align__(16) unsigned table[128];
    unsigned lane = threadIdx.x;
    table[lane] = lane + 1;
    __syncthreads();
    unsigned address = __cvta_generic_to_shared(table + offsets[lane % 32]);
    unsigned a = 0, b = 0, c = 0, d = 0;
    for (int i = 0; i < steps; i += 16) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if constexpr (Width == 1)
                asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(a) : "r"(address));
            if constexpr (Width == 2)
                asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];"
                             : "=r"(a), "=r"(b) : "r"(address));
            if constexpr (Width == 4)
                asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(address));
        }
    }
    output[blockIdx.x * blockDim.x + lane] = a + b + c + d;
}

extern "C" int read_grid(unsigned* y, int grid, int steps, const unsigned* offsets,
                         int words, cudaStream_t stream) {
    if (grid < 1 || steps <= 0 || steps % 16 != 0 || !offsets) return cudaErrorInvalidValue;
    switch (words) {
        case 1: shared_reads<1><<<grid, 128, 0, stream>>>(y, offsets, steps); break;
        case 2: shared_reads<2><<<grid, 128, 0, stream>>>(y, offsets, steps); break;
        case 4: shared_reads<4><<<grid, 128, 0, stream>>>(y, offsets, steps); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
