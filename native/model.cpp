#include "model.h"
#include "options.h"
#include <ATen/core/grad_mode.h>
#include <ATen/ops/_flash_attention_forward.h>
#ifdef HNET_CUDA
#include <torch/csrc/autograd/custom_function.h>
#endif

namespace hn {
using namespace at::indexing;
#ifdef HNET_CUDA
using Ctx = torch::autograd::AutogradContext;
using Grads = torch::autograd::variable_list;
struct Rotate : torch::autograd::Function<Rotate> {
    static Tensor forward(Ctx *c, Tensor x, Tensor table, Tensor pos) {
        c->save_for_backward({table, pos});
        return rotate_cuda(x, table, pos, false);
    }
    static Grads backward(Ctx *c, Grads g) {
        auto v = c->get_saved_variables();
        return {rotate_cuda(g[0].contiguous(), v[0], v[1], true), Tensor(), Tensor()};
    }
};
struct Gate : torch::autograd::Function<Gate> {
    static Tensor forward(Ctx *c, Tensor x) {
        c->save_for_backward({x});
        return swiglu_cuda(x);
    }
    static Grads backward(Ctx *c, Grads g) {
        return {swiglu_cuda(c->get_saved_variables()[0], g[0].contiguous())};
    }
};
struct Expand : torch::autograd::Function<Expand> {
    static Tensor forward(Ctx *c, Tensor z, Tensor p, Tensor idx) {
        auto state = expand_cuda(z, p, idx);
        c->save_for_backward({z, p, idx, state});
        return state;
    }
    static Grads backward(Ctx *c, Grads g) {
        auto v = c->get_saved_variables();
        auto [dz, dp] = expand_backward_cuda(v[0], v[1], v[2], v[3], g[0].contiguous());
        return {dz, dp, Tensor()};
    }
};
#endif

static Tensor rotate(Tensor qkv, Tensor table, const Layout &l) {
#ifdef HNET_CUDA
    if (qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16)
        return Rotate::apply(qkv, table, l.positions);
#endif
    auto pair = qkv.slice(1, 0, 2).to(at::kFloat).reshape({qkv.size(0), -1, head / 2, 2});
    auto r = table.index_select(0, l.positions).unsqueeze(1);
    auto u = pair.select(-1, 0), v = pair.select(-1, 1);
    auto c = r.select(-1, 0), s = r.select(-1, 1);
    auto qk = at::stack({u * c - v * s, u * s + v * c}, -1).reshape({qkv.size(0), 2, -1, head});
    return at::cat({qk.to(qkv.scalar_type()), qkv.slice(1, 2)}, 1);
}

static Tensor gate(Tensor x) {
#ifdef HNET_CUDA
    if (x.is_cuda() && x.scalar_type() == at::kBFloat16)
        return Gate::apply(x);
#endif
    auto parts = x.chunk(2, -1);
    return at::silu(parts[0]) * parts[1];
}

// Reference path for CPU and fp32 diagnostics. No attention across packed rows.
static Tensor dense(Tensor x, Tensor mask, double scale) {
    auto qkv = x.transpose(1, 3).unbind(2);
    return at::scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], mask, 0, false, scale)
        .transpose(1, 2);
}
static Tensor attend(Tensor qkv, const Layout &l, Tensor mask, double scale, Cache *cache) {
    int t = l.length, h = qkv.size(2);
    bool packed = l.cu.defined();
    if (cache) {
        if (!cache->keys.defined()) {
            cache->keys = at::empty({1, h, context, head}, qkv.options());
            cache->values = at::empty_like(cache->keys);
        }
        if (qkv.size(0) > 1) {
            // Single-prompt prefill. The core cache advances only on boundaries.
            int length = qkv.size(0);
            cache->keys.narrow(2, 0, length).copy_(qkv.select(1, 1).transpose(0, 1));
            cache->values.narrow(2, 0, length).copy_(qkv.select(1, 2).transpose(0, 1));
            return attend(qkv, l, mask, scale, nullptr);
        }
        auto q = qkv.select(1, 0).unsqueeze(2);
        cache->keys.select(2, t - 1).copy_(qkv.select(1, 1));
        cache->values.select(2, t - 1).copy_(qkv.select(1, 2));
        int start = packed ? 0 : std::max(0, t - window);
        return at::scaled_dot_product_attention(q, cache->keys.slice(2, start, t),
                                                cache->values.slice(2, start, t), {}, 0, false,
                                                scale)
            .reshape({1, h * head});
    }
    if (!packed)
        qkv = qkv.view({-1, t, 3, h, head});
#ifdef HNET_CUDA
    if (qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16) {
        auto q = qkv.unbind(-3);
        std::optional<Tensor> cu = packed ? std::make_optional(l.cu) : std::nullopt;
        auto result =
            at::_flash_attention_forward(q[0], q[1], q[2], cu, cu, t, t, 0., true, false, scale,
                                         packed || window >= t ? -1 : window - 1, 0);
        return std::get<0>(result).reshape({-1, h * head});
    }
#endif
    if (!packed)
        return dense(qkv, mask.slice(0, 0, t).slice(1, 0, t), scale).reshape({-1, h * head});
    auto cpu = l.cu.cpu();
    auto offsets = cpu.data_ptr<int>();
    std::vector<Tensor> out;
    for (int i = 1; i < cpu.numel(); ++i) {
        int n = offsets[i] - offsets[i - 1];
        auto block = qkv.slice(0, offsets[i - 1], offsets[i]).unsqueeze(0);
        out.push_back(
            dense(block, at::ones({n, n}, mask.options()).tril(), scale).reshape({n, h * head}));
    }
    return at::cat(out);
}

Model::Model(at::Device dev, int vocab, bool bf16, double scale, bool flat)
    : device(dev), vocab(vocab), bf16(bf16), flat(flat), scale(scale) {
    at::NoGradGuard guard;
    auto matrix = [&](std::string name, int out, int in, int fan = 0) {
        double r = 1. / std::sqrt(fan ? fan : in);
        return weights[name] = at::empty({out, in}).uniform_(-r, r);
    };
    weights["embedding"] = at::randn({vocab, flat ? inner : outer});
    if (!flat) {
        weights["router"] = at::eye(outer).repeat({2, 1});
        weights["increase"] = at::zeros({inner - outer});
        weights["skip"] = at::zeros({outer, outer});
    }
    for (std::string stack : {"enc", "core", "dec"}) {
        if (flat && stack != "core")
            continue;
        int d = stack == "core" ? inner : outer;
        int active = 8 * d / 3, f = (active + 15) / 16 * 16;
        for (int i = 0; i < (flat ? 10 : stack == "core" ? 8 : 4); ++i) {
            auto k = stack + "_" + std::to_string(i) + "_";
            weights[k + "n1"] = at::ones({d});
            weights[k + "n2"] = at::ones({d});
            matrix(k + "qkv", 3 * d, d);
            matrix(k + "out", d, d);
            // Spare lanes are zero on both sides, so gradients stay exactly zero.
            matrix(k + "up", 2 * f, d).view({2, f, d}).slice(1, active).zero_();
            matrix(k + "down", d, f, active).slice(1, active).zero_();
        }
        weights[stack + "_norm"] = at::ones({d});
    }
    matrix("lm", vocab, flat ? inner : outer);
    if (!flat) {
        unused["encoder_sequence_model.lm_head.weight"] =
            at::empty({vocab, outer}).uniform_(-.125, .125);
        unused["decoder_sequence_model.embedding.weight"] = at::randn({vocab, outer});
        unused["transformer.embedding.weight"] = at::randn({1, inner});
        unused["transformer.lm_head.weight"] =
            at::empty({1, inner}).uniform_(-1. / sqrt(inner), 1. / sqrt(inner));
    }
    for (auto &[k, w] : weights)
        w = w.to(dev).set_requires_grad(true);
    auto angles = at::arange(context, at::kFloat).unsqueeze(1) *
                  at::pow(10000., -at::arange(0, head, 2, at::kFloat) / head);
    rope = at::stack({angles.cos(), angles.sin()}, -1).to(dev);
    mask = at::ones({context, context}, at::kBool).tril().triu(1 - window).to(dev);
}
void Model::inference() {
    for (auto &[name, w] : weights) {
        w = w.detach();
        if (bf16 && w.dim() == 2 && name != "embedding")
            w = w.to(at::kBFloat16);
    }
}
Tensor Model::linear(const Tensor &x, const std::string &k) const {
    auto w = weights.at(k);
    return bf16 ? at::linear(x.to(at::kBFloat16), w.to(at::kBFloat16)) : at::linear(x, w);
}
Tensor Model::norm(const Tensor &x, const std::string &k) const {
    return at::rms_norm(x, {x.size(-1)}, weights.at(k), std::numeric_limits<float>::epsilon());
}
Tensor Model::stack(Tensor x, std::string name, const Layout &l, Decode *decode) {
    int d = x.size(-1);
    for (int i = 0; i < (flat ? 10 : name == "core" ? 8 : 4); ++i) {
        auto k = name + "_" + std::to_string(i) + "_";
        auto qkv = linear(norm(x, k + "n1"), k + "qkv").view({-1, 3, d / head, head});
        auto y =
            attend(rotate(qkv, rope, l), l, mask, scale, decode ? &decode->layers[k] : nullptr);
        x = x + linear(y, k + "out");
        x = x + linear(gate(linear(norm(x, k + "n2"), k + "up")), k + "down");
    }
    return norm(x, name + "_norm");
}

static Tensor normalize(Tensor x) {
    x = x.to(at::kFloat);
    return x / x.norm(2, -1, true).clamp_min(1e-8);
}
static Tensor expand(Tensor z, Tensor p, Tensor b, Tensor idx) {
#ifdef HNET_CUDA
    if (z.is_cuda())
        return Expand::apply(z.contiguous(), p.contiguous(), idx);
#endif
    auto selected = z.index_select(0, idx.flatten()).view({p.size(0), p.size(1), outer});
    auto gates = (p * b).unsqueeze(-1);
    std::vector<Tensor> states{selected.select(1, 0)};
    for (int t = 1; t < p.size(1); ++t)
        states.push_back(at::lerp(states.back(), selected.select(1, t), gates.select(1, t)));
    auto c = at::where(b, p, 1 - p);
    return at::stack(states, 1) * (c + (1 - c).detach()).unsqueeze(-1);
}
Output Model::forward(Tensor ids, Tensor lengths, Decode *prefill) {
    int B = ids.size(0), T = ids.size(1);
    check(T >= 1 && T <= context && B > 0 && ids.numel() < INT_MAX / inner, "Bad batch dimensions");
    check(!prefill || (B == 1 && !lengths.defined() && !prefill->position),
          "Prefill needs one unpadded prompt and a fresh cache");
    auto time = at::arange(T, ids.options().dtype(at::kInt));
    Layout full{{}, time.repeat({B}), T};
    auto embedding = at::embedding(weights.at("embedding"), ids.flatten());
    if (flat) {
        auto y = stack(embedding, "core", full, prefill);
        if (prefill)
            prefill->position = T;
        auto p = at::ones({B, T}, rope.options());
        return {linear(y, "lm").view({B, T, vocab}), p, p > 0};
    }
    auto x = stack(embedding, "enc", full, prefill);
    auto qk = linear(x, "router").view({B, T, 2, outer}).unbind(2);
    auto q = normalize(qk[0].slice(1, 1)), k = normalize(qk[1].slice(1, 0, T - 1));
    auto sim = (q * k).sum(-1);
    auto p = at::cat({at::ones({B, 1}, sim.options()), ((1 - sim) * 0.5).clamp(0, 1)}, 1);
    if (lengths.defined())
        p = p * (time < lengths.unsqueeze(1));
    auto b = p >= 0.5;
    if (capacity) {
        // Keep the graph memory-safe even for all-boundary batches. Discard
        // this replay and recompute eagerly before any update on overflow.
        overflow = b.sum(at::kInt) > capacity;
        p = p * (overflow.logical_not() | (time == 0));
        b = p >= 0.5;
    }
    auto local = at::cumsum(b, 1, at::kInt);
    auto ends = at::cumsum(local.select(1, T - 1), 0, at::kInt);
    auto cu = at::cat({at::zeros({1}, ends.options()), ends});
    auto idx = (local - 1) + cu.slice(0, 0, B).unsqueeze(1);
    Tensor keep;
#ifdef HNET_CUDA
    if (capacity) {
        keep = compact_cuda(b, idx, capacity);
        // Keep extra rows in isolated dummy sequences of at most T tokens.
        // No real query sees them and Expand writes zero adjoints for them.
        int extra = (capacity + T - 1) / T;
        auto tail = (ends.select(0, B - 1) + at::arange(1, extra + 1, cu.options()) * T)
                        .clamp_max(capacity);
        cu = at::cat({cu, tail});
    } else
#endif
        keep = at::nonzero(b.flatten()).flatten();
    auto pos = local.flatten().index_select(0, keep) - 1;
    auto encoded =
        at::cat({x.index_select(0, keep), weights.at("increase").expand({keep.numel(), -1})}, 1);
    auto z = stack(encoded, "core", {cu, pos, prefill ? int(keep.numel()) : T}, prefill)
                 .slice(1, 0, outer);
    auto states = expand(z, p, b, idx).view({-1, outer});
    if (prefill) {
        prefill->position = T;
        prefill->chunks = keep.numel();
        prefill->previous_key = normalize(qk[1].select(1, T - 1));
        prefill->state = states.narrow(0, T - 1, 1).clone();
    }
    auto y = states + linear(x, "skip");
    return {linear(stack(y, "dec", full, prefill), "lm").view({B, T, vocab}), p, b};
}

Tensor Model::next(int token, Decode &c) {
    check(c.position < context && token >= 0 && token < vocab, "Invalid decode position or token");
    auto position = [&](int i) { return at::full({1}, i, rope.options().dtype(at::kInt)); };
    Layout full{{}, position(c.position), c.position + 1};
    auto embedding = weights.at("embedding").slice(0, token, token + 1);
    if (flat) {
        ++c.position;
        return linear(stack(embedding, "core", full, &c), "lm").to(at::kFloat);
    }
    auto x = stack(embedding, "enc", full, &c);
    auto qk = linear(x, "router").chunk(2, -1);
    auto p = c.position ? ((1 - (normalize(qk[0]) * c.previous_key).sum()) * .5).clamp(0, 1)
                        : at::ones({}, x.options());
    c.previous_key = normalize(qk[1]);
    if (!c.position || p.item<float>() >= .5f) {
        auto input = at::cat({x, weights.at("increase").unsqueeze(0)}, 1);
        Layout core{position(0), position(c.chunks), c.chunks + 1};
        auto z = stack(input, "core", core, &c).slice(1, 0, outer);
        c.state = c.chunks ? at::lerp(c.state, z, p) : z;
        ++c.chunks;
    }
    ++c.position;
    return linear(stack(c.state + linear(x, "skip"), "dec", full, &c), "lm").to(at::kFloat);
}
} // namespace hn
