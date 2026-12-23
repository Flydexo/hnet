#pragma once
#include "batch.h"
#include <ATen/core/grad_mode.h>
#include <chrono>
#include <csignal>
#include <future>
#include <iomanip>
#include <torch/serialize/archive.h>

namespace hn {
using Clock = std::chrono::steady_clock;
using Metrics = std::map<std::string, double>;
inline volatile std::sig_atomic_t interrupted = 0;

struct Run {
    fs::path dir;
    std::ofstream log;
    Run(std::string path, const Options &options, bool continuing) : dir(path) {
        check(!path.empty(), "Set out to a run directory");
        fs::create_directories(dir);
        check(continuing || !fs::exists(dir / "metrics.jsonl"),
              "Run exists. Use a fresh out or resume.");
        auto config = dir / (continuing ? "resume.cfg" : "run.cfg");
        std::ofstream cfg(config);
        for (auto &[key, value] : options.resolved)
            cfg << key << "=" << value << "\n";
        cfg.close();
        check(cfg.good(), "Cannot write run settings");
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open(dir / "metrics.jsonl", std::ios::app);
    }
    void emit(int step, Metrics metrics) {
        std::ostringstream s;
        s << std::setprecision(12) << "{\"step\":" << step;
        for (auto &[key, val] : metrics) {
            check(std::isfinite(val), "Nonfinite metric " + key);
            s << ",\"" << key << "\":" << val;
        }
        s << "}";
        log << s.str() << std::endl;
        std::cout << s.str() << std::endl;
    }
};

struct Config {
    int batch, micro, steps, eval_batches, eval_every, save_every, log_every, seed;
    bool repeat, shuffle;
    double lr, beta1, beta2, wd, clip, warmup, decay, ratio, coefficient;
    Config(Options &o)
        : batch(o.integer("batch", 32, 1, 16384)), micro(o.integer("micro", batch, 1, batch)),
          steps(o.integer("steps", 1000, 1)), eval_batches(o.integer("eval_batches", 0)),
          eval_every(o.integer("eval_every", 100)), save_every(o.integer("save_every", 100)),
          log_every(o.integer("log_every", 10, 1)), seed(o.integer("shuffle_seed", 0)),
          repeat(o.integer("repeat", 1, 0, 1)), shuffle(o.integer("shuffle", 1, 0, 1)),
          lr(o.real("lr", "0.005", 1e-12, 1)), beta1(o.real("beta1", "0.9", 0, 0.999999)),
          beta2(o.real("beta2", "0.95", 0, 0.999999)), wd(o.real("weight_decay", "0.05", 0, 10)),
          clip(o.real("clip", "1.0", 1e-9)), warmup(o.real("warmup", "0.1", 0, 1)),
          decay(o.real("decay", "0.2", 0, 1)), ratio(o.real("ratio", "3", 1.0001)),
          coefficient(o.real("ratio_weight", "0.03")) {
        check(warmup + decay <= 1, "warmup + decay must be <=1");
    }
    double rate(int completed) const {
        int w = steps * warmup, d = steps * decay;
        if (completed < w)
            return lr * (completed + 1) / w;
        if (completed < steps - d)
            return lr;
        return lr * (1 - std::sqrt(double(completed - steps + d) / d));
    }
};

// Base widths equal the muP reference widths. AdamW therefore needs only
// the two decay groups (matrices vs vectors).
struct Group {
    std::vector<Tensor> params, m, v;
    void add(Tensor w) {
        params.push_back(w);
        m.push_back(at::zeros_like(w));
        v.push_back(at::zeros_like(w));
    }
    void update(const Config &cfg, double lr, double wd, Tensor step) {
        std::vector<Tensor> grads;
        for (auto &p : params)
            grads.push_back(p.grad());
        std::vector<Tensor> steps(params.size(), step);
        at::_fused_adamw_(params, grads, m, v, {}, steps, lr, cfg.beta1, cfg.beta2, wd, 1e-8, false,
                          false);
        for (auto &p : params)
            p.mutable_grad() = Tensor();
    }
};
struct Adam {
    Group groups[2];
    Tensor iteration;
    explicit Adam(Model &model) : iteration(at::zeros({}, model.rope.options())) {
        for (auto &[name, w] : model.weights)
            groups[w.dim() >= 2].add(w);
    }
    Tensor update(const Config &cfg, double lr) {
        at::NoGradGuard guard;
        std::vector<Tensor> g;
        for (auto &group : groups)
            for (auto &p : group.params)
                g.push_back(p.grad());
        auto norm = at::stack(at::_foreach_norm(g)).norm();
        at::_foreach_mul_(g, (cfg.clip / (norm + 1e-6)).clamp_max(1));
        iteration.add_(1);
        groups[0].update(cfg, lr, 0, iteration);
        groups[1].update(cfg, lr, cfg.wd, iteration);
        return norm;
    }
};
struct Progress {
    int step = 0;
    int64_t cursor = 0, tokens = 0;
    double best = std::numeric_limits<double>::infinity();
};
inline void checkpoint(const fs::path &path, const Model &model, Adam &adam, Progress state,
                       const std::string &signature) {
    torch::serialize::OutputArchive ar;
    ar.write("format", c10::IValue("hnet-base-1"));
    ar.write("signature", c10::IValue(signature));
    ar.write("step", c10::IValue(state.step));
    ar.write("cursor", c10::IValue(state.cursor));
    ar.write("tokens", c10::IValue(state.tokens));
    ar.write("best", c10::IValue(state.best));
    ar.write("scale", c10::IValue(model.scale));
    for (auto &[name, w] : model.weights)
        ar.write(name, w.detach().cpu());
    int u = 0;
    for (auto &[name, w] : model.unused)
        ar.write("unused" + std::to_string(u++), w);
    int i = 0;
    for (auto &g : adam.groups)
        for (size_t j = 0; j < g.m.size(); ++j, ++i) {
            ar.write("m" + std::to_string(i), g.m[j].cpu());
            ar.write("v" + std::to_string(i), g.v[j].cpu());
        }
    auto tmp = path.string() + ".tmp";
    // LibTorch's zip writer can throw again during unwinding on a short
    // write. Keep its stream position consistent, then check the actual file
    // before replacing the previous good checkpoint.
    std::ofstream file(tmp, std::ios::binary);
    check(file.good(), "Cannot open " + tmp);
    ar.save_to([&](const void *block, size_t n) {
        file.write(static_cast<const char *>(block), n);
        return n;
    });
    file.close();
    if (!file.good()) {
        fs::remove(tmp);
        throw std::runtime_error("Checkpoint write failed. Check free space at " + tmp);
    }
    fs::rename(tmp, path);
}
inline Progress restore(std::string path, Model &model, Adam *adam = nullptr,
                        std::string signature = "") {
    at::NoGradGuard guard;
    torch::serialize::InputArchive ar;
    ar.load_from(path, at::kCPU);
    auto value = [&](std::string k) {
        c10::IValue v;
        ar.read(k, v);
        return v;
    };
    check(value("format").toStringRef() == "hnet-base-1" &&
              value("scale").toDouble() == model.scale,
          "Checkpoint architecture/scale mismatch");
    auto load = [&](std::string name, Tensor t) {
        Tensor saved;
        ar.read(name, saved);
        check(saved.sizes() == t.sizes() && saved.dtype() == t.dtype(), "Bad tensor " + name);
        t.copy_(saved);
    };
    for (auto &[name, w] : model.weights)
        load(name, w);
    int u = 0;
    for (auto &[name, w] : model.unused)
        load("unused" + std::to_string(u++), w);
    Progress s{int(value("step").toInt()), value("cursor").toInt(), value("tokens").toInt(),
               value("best").toDouble()};
    if (adam) {
        check(value("signature").toStringRef() == signature,
              "Resume requires matching data, optimizer and schedule. Use init= for a new run.");
        int i = 0;
        for (auto &g : adam->groups)
            for (size_t j = 0; j < g.m.size(); ++j, ++i) {
                load("m" + std::to_string(i), g.m[j]);
                load("v" + std::to_string(i), g.v[j]);
            }
        adam->iteration.fill_(s.step);
    }
    return s;
}

// Accumulate sums on-device. Normalize CE by valid targets, ratio by rows,
// including for uneven microbatches and a partial final record.
inline Tensor process(Model &model, const Config &cfg, const Batch &batch, bool train) {
    int rows = batch.host.size(0);
    auto full = batch.host.to(model.device, at::kLong, true);
    Tensor totals;
    for (int start = 0; start < rows; start += cfg.micro) {
        auto chunk = full.slice(0, start, start + cfg.micro);
        auto ids = chunk.slice(1, 0, context),
             targets = chunk.slice(1, context, 2 * context).reshape({-1});
        auto lengths = batch.padded ? chunk.select(1, 2 * context) : Tensor{};
        auto [logits, p, b] = model.forward(ids, lengths);
        auto scores = logits.flatten(0, 1).to(at::kFloat);
        auto ce = at::cross_entropy_loss(scores, targets, {}, at::Reduction::Sum, -100);
        auto prob = p.sum(1), count = b.sum(1, false, at::kFloat);
        if (batch.padded) {
            prob = prob / lengths;
            count = count / lengths;
        } else {
            prob = prob / context;
            count = count / context;
        }
        auto r = cfg.ratio;
        auto ratio =
            model.flat ? at::zeros_like(ce)
                       : (r / (r - 1) * ((r - 1) * prob * count + (1 - prob) * (1 - count))).sum();
        auto loss = ce / batch.valid + ratio * (cfg.coefficient / rows);
        if (train)
            loss.backward();
        auto correct = train ? at::zeros_like(ce) : scores.argmax(-1).eq(targets).sum(at::kFloat);
        auto sums = at::stack({ce.detach(), ratio.detach(), b.sum(at::kFloat), correct});
        totals = totals.defined() ? totals + sums : sums;
    }
    return totals;
}
inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
inline double evaluate(Model &model, const Config &cfg, const Corpus &data, Run &run, int step) {
    at::NoGradGuard guard;
    Sampler sampler{data, false, model.device.is_cuda(), 0, -1, {}};
    auto start = Clock::now();
    int64_t valid = 0, inputs = 0;
    size_t n =
        cfg.eval_batches ? std::min(data.rows, size_t(cfg.eval_batches) * cfg.batch) : data.rows;
    Tensor sums = at::zeros({4}, model.rope.options().dtype(at::kDouble));
    for (size_t i = 0; i < n; i += cfg.batch) {
        auto batch = sampler.get(i, std::min(size_t(cfg.batch), n - i));
        valid += batch.valid;
        inputs += batch.inputs;
        sums += process(model, cfg, batch, false);
    }
    auto host = sums.cpu();
    auto a = host.data_ptr<double>();
    double ce = a[0] / valid;
    run.emit(step, {{"eval/cross_entropy", ce},
                    {"eval/bits_per_token", ce / std::log(2.)},
                    {"eval/perplexity", std::exp(ce)},
                    {"eval/accuracy", a[3] / valid},
                    {"eval/ratio_loss", a[1] / n},
                    {"eval/compression", inputs / a[2]},
                    {"eval/targets", double(valid)},
                    {"eval/tokens_per_s", inputs / seconds(start)}});
    return ce;
}
} // namespace hn
