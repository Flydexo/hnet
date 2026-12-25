#pragma once
#include "training.h"
#ifdef HNET_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#endif

namespace hn {
// Replay forward + backward only. AdamW and checkpoint boundaries stay eager.
// Static input and gradient storage must outlive the captured graph.
struct GraphStep {
    int capacity, fallbacks = 0;
#ifdef HNET_CUDA
    Batch fixed;
    Tensor totals, overflow;
    std::map<std::string, Tensor> gradients;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
    Tensor operator()(Model &m, const Config &cfg, const Batch &batch) {
#ifdef HNET_CUDA
        if (capacity && batch.valid == int64_t(cfg.batch) * context) {
            if (!graph) {
                fixed = batch;
                fixed.host = batch.host.to(m.device);
                m.capacity = capacity;
                // Warm up libraries and the caching allocator off the default stream.
                for (int i = 0; i < 2; ++i) {
                    process(m, cfg, fixed, true);
                    for (auto &[key, w] : m.weights)
                        w.mutable_grad() = Tensor();
                }
                graph = std::make_unique<at::cuda::CUDAGraph>();
                graph->capture_begin({}, cudaStreamCaptureModeThreadLocal);
                totals = process(m, cfg, fixed, true);
                graph->capture_end();
                overflow = m.overflow;
                m.capacity = 0;
                for (auto &[key, w] : m.weights)
                    gradients[key] = w.grad();
            } else {
                fixed.host.copy_(batch.host, true);
                for (auto &[key, w] : m.weights)
                    w.mutable_grad() = gradients.at(key);
            }
            graph->replay();
            if (capacity == cfg.batch * context || !overflow.item<bool>())
                return totals;
            ++fallbacks;
            for (auto &[key, w] : m.weights)
                w.mutable_grad() = Tensor();
        }
#endif
        return process(m, cfg, batch, true);
    }
    explicit GraphStep(int capacity) : capacity(capacity) {}
};
} // namespace hn
