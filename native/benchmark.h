#pragma once
#include "training.h"

namespace hn {
// Exclude file I/O and warmup. The final scalar read waits for all work
// on the model stream, including the last vocabulary projection.
inline void benchmark(Model &model, Options &o) {
    int batch = o.integer("batch", 32, 1, 16384);
    int iterations = o.integer("iterations", 50, 1, 100000);
    int warmups = o.integer("warmups", 5, 0, 10000);
    int decode = o.integer("decode", 64, 0, context);
    auto path = o.get("out");
    o.finish();
    Run run(path, o, false);
    at::NoGradGuard guard;
    model.inference();
    auto ids = at::randint(model.vocab, {batch, context}, model.rope.options().dtype(at::kLong));
    auto measure = [&](int count) {
        Output output;
        for (int i = 0; i < count; ++i)
            output = model.forward(ids);
        if (count)
            check(std::isfinite(output.logits[0][0][0].item<float>()), "Nonfinite logits");
        return output;
    };
    measure(warmups);
    auto start = Clock::now();
    auto output = measure(iterations);
    double elapsed = seconds(start);
    Metrics metrics{
        {"benchmark/forward_tokens_per_s", double(batch) * context * iterations / elapsed},
        {"benchmark/forward_ms", elapsed * 1000 / iterations},
        {"benchmark/compression", 1. / output.b.to(at::kFloat).mean().item<float>()}};
    if (decode) {
        Decode state;
        model.next(0, state).sum().item<float>();
        state = Decode{};
        start = Clock::now();
        Tensor logits;
        auto row = ids[0].cpu();
        for (int i = 0; i < decode; ++i)
            logits = model.next(row[i].item<int>(), state);
        logits.sum().item<float>();
        metrics["benchmark/cached_tokens_per_s"] = decode / seconds(start);
        metrics["benchmark/cached_chunks"] = state.chunks;
    }
    run.emit(0, metrics);
}
} // namespace hn
