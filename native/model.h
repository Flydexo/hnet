#pragma once
#include <ATen/ATen.h>
#include <map>
#include <string>

namespace hn {
using at::Tensor;
inline int context = 4096, window = 4096;
constexpr int outer = 64, inner = 128, head = 16;

struct Output {
    Tensor logits, p, b;
};
struct Layout {
    Tensor cu, positions;
    int length;
};
struct Cache {
    Tensor keys, values;
};
struct Decode {
    std::map<std::string, Cache> layers;
    Tensor previous_key, state;
    int position = 0, chunks = 0;
};
struct Model {
    at::Device device;
    int vocab;
    bool bf16, flat;
    double scale;
    std::map<std::string, Tensor> weights, unused;
    Tensor rope, mask;
    // Nonzero only during CUDA graph warmup and capture.
    int capacity = 0;
    Tensor overflow;
    Model(at::Device dev, int vocab, bool bf16, double scale, bool flat = false);
    Output forward(Tensor ids, Tensor lengths = {}, Decode *prefill = nullptr);
    Tensor next(int token, Decode &cache);
    void inference();

  private:
    Tensor stack(Tensor x, std::string name, const Layout &layout, Decode *decode = nullptr);
    Tensor linear(const Tensor &x, const std::string &k) const;
    Tensor norm(const Tensor &x, const std::string &k) const;
};

#ifdef HNET_CUDA
Tensor compact_cuda(Tensor boundaries, Tensor index, int capacity);
Tensor rotate_cuda(Tensor qkv, Tensor rope, Tensor pos, bool reverse);
Tensor swiglu_cuda(Tensor x, Tensor grad = {});
Tensor expand_cuda(Tensor z, Tensor p, Tensor indices);
std::pair<Tensor, Tensor> expand_backward_cuda(Tensor z, Tensor p, Tensor indices, Tensor states,
                                               Tensor grad);
#endif
} // namespace hn
