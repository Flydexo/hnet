#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>

namespace hn {
using at::Tensor;
using Pair = __nv_bfloat162;
static cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream(); }
static Pair *pairs(Tensor t) { return reinterpret_cast<Pair *>(t.data_ptr<at::BFloat16>()); }

__global__ void compact(const bool *b, const int *idx, int64_t *keep, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n && b[i])
        keep[idx[i]] = i;
}
Tensor compact_cuda(Tensor boundaries, Tensor index, int capacity) {
    auto keep = at::zeros({capacity}, index.options().dtype(at::kLong));
    int n = boundaries.numel();
    compact<<<(n + 255) / 256, 256, 0, stream()>>>(
        boundaries.data_ptr<bool>(), index.data_ptr<int>(), keep.data_ptr<int64_t>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return keep;
}

// Interleaved rotary pairs. Q and K share positions, V is copied unchanged.
__global__ void rotary(const Pair *x, const float2 *table, const int *pos, Pair *y, int count,
                       int width, bool reverse) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count)
        return;
    if (i % (3 * width) >= 2 * width) {
        y[i] = x[i];
        return;
    }
    float2 a = __bfloat1622float2(x[i]);
    auto r = table[pos[i / (3 * width)] * 8 + (i & 7)];
    if (reverse)
        r.y = -r.y;
    y[i] = __floats2bfloat162_rn(__fmul_rn(a.x, r.x) - __fmul_rn(a.y, r.y),
                                 __fmul_rn(a.y, r.x) + __fmul_rn(a.x, r.y));
}
Tensor rotate_cuda(Tensor x, Tensor table, Tensor pos, bool reverse) {
    auto y = at::empty_like(x);
    int n = x.numel() / 2;
    rotary<<<(n + 255) / 256, 256, 0, stream()>>>(
        pairs(x), reinterpret_cast<float2 *>(table.data_ptr<float>()), pos.data_ptr<int>(),
        pairs(y), n, x.size(2) * 8, reverse);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <bool backward>
__global__ void gated(const Pair *x, const Pair *grad, Pair *y, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int j = i + (i / width) * width;
    auto a = __bfloat1622float2(x[j]);
    // Preserve the intermediate BF16 rounding of SiLU and multiply.
    // Even a small difference upstream can flip a hard routing decision.
    float denx = 1.f + expf(-a.x), deny = 1.f + expf(-a.y);
    Pair silu = __floats2bfloat162_rn(a.x / denx, a.y / deny);
    if constexpr (backward) {
        float u = 1.f / denx, v = 1.f / deny;
        auto g = __bfloat1622float2(__hmul2(grad[i], x[j + width]));
        y[j] = __floats2bfloat162_rn(g.x * u * (1.f + a.x * (1.f - u)),
                                     g.y * v * (1.f + a.y * (1.f - v)));
        y[j + width] = __hmul2(grad[i], silu);
    } else
        y[i] = __hmul2(silu, x[j + width]);
}
Tensor swiglu_cuda(Tensor x, Tensor grad) {
    int n = x.numel() / 4, w = x.size(1) / 4;
    auto y =
        grad.defined() ? at::empty_like(x) : at::empty({x.size(0), x.size(1) / 2}, x.options());
    if (grad.defined())
        gated<true><<<(n + 255) / 256, 256, 0, stream()>>>(pairs(x), pairs(grad), pairs(y), n, w);
    else
        gated<false><<<(n + 255) / 256, 256, 0, stream()>>>(pairs(x), nullptr, pairs(y), n, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// One warp scans a channel in 32-token tiles. Compose affine maps (a,b)
// representing s -> a*s+b. Each sequence starts its own independent scan.
// Forward uses a=1,b=0 between boundaries. Reverse uses the NEXT gate.
template <bool backward>
__global__ void scan(const float *z, const float *p, const int *idx, float *states, int T,
                     const float *dy, float *dz, float *partial) {
    int lane = threadIdx.x % 32;
    int d = blockIdx.x * 8 + threadIdx.x / 32;
    int start = blockIdx.y * T;
    float carry = 0;
    for (int tile = 0; tile < T; tile += 32) {
        int t = backward ? T - 1 - tile - lane : tile + lane;
        bool valid = t >= 0 && t < T;
        int i = start + t;
        int j = i * 64 + d;
        int packed = valid ? idx[i] * 64 + d : 0;
        bool keep = valid && p[i] >= .5f;
        float gate = keep ? p[i] : 0.f;
        float a, b;
        if constexpr (backward) {
            a = valid && t + 1 < T && p[i + 1] >= .5f ? 1.f - p[i + 1] : 1.f;
            b = valid ? dy[j] : 0.f;
        } else {
            a = 1.f - gate;
            b = keep ? gate * z[packed] : 0.f;
        }
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            float prev_a = __shfl_up_sync(0xffffffff, a, offset);
            float prev_b = __shfl_up_sync(0xffffffff, b, offset);
            if (lane >= offset) {
                b = fmaf(a, prev_b, b);
                a *= prev_a;
            }
        }
        float s = fmaf(a, carry, b);
        carry = __shfl_sync(0xffffffff, s, 31);
        if (valid) {
            if constexpr (backward) {
                // Straight-through confidence gradient plus the gate's EMA derivative.
                float dp = dy[j] * states[j] * (keep ? 1.f : -1.f);
                if (keep) {
                    dz[packed] = gate * s;
                    if (t > 0)
                        dp += s * (z[packed] - states[j - 64]);
                }
                partial[d * (gridDim.y * T) + i] = dp;
            } else
                states[j] = s;
        }
    }
}
Tensor expand_cuda(Tensor z, Tensor p, Tensor idx) {
    auto states = at::empty({p.size(0), p.size(1), 64}, z.options());
    scan<false><<<dim3(8, p.size(0)), 256, 0, stream()>>>(
        z.data_ptr<float>(), p.data_ptr<float>(), idx.data_ptr<int>(), states.data_ptr<float>(),
        p.size(1), nullptr, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return states;
}
std::pair<Tensor, Tensor> expand_backward_cuda(Tensor z, Tensor p, Tensor idx, Tensor states,
                                               Tensor grad) {
    auto dz = at::zeros_like(z), partial = at::empty({64, p.size(0), p.size(1)}, p.options());
    scan<true><<<dim3(8, p.size(0)), 256, 0, stream()>>>(
        z.data_ptr<float>(), p.data_ptr<float>(), idx.data_ptr<int>(), states.data_ptr<float>(),
        p.size(1), grad.data_ptr<float>(), dz.data_ptr<float>(), partial.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dz, partial.sum(0)};
}
} // namespace hn
