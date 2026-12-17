"""Estimate useful forward and backward matrix FLOPs for H-Net."""

import math
import warnings

import torch
from torch import nn


def peak_tflops(device, override):
    if override is not None:
        if not math.isfinite(override) or override <= 0:
            raise ValueError("profiling.peak_tflops must be finite and positive")
        return override
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    # Dense BF16 tensor core throughput. Avoid guessing ambiguous GPU variants.
    for gpu, peak in {
        "A10G": 125, "A100": 312, "L4": 121, "L40S": 362,
        "H100 PCIe": 756, "H100 80GB HBM3": 989, "H200": 989,
    }.items():
        if name.removeprefix("NVIDIA ") == gpu or name.startswith(f"NVIDIA {gpu} "):
            return peak
    warnings.warn(f"Unknown peak for {name}. Set profiling.peak_tflops to enable MFU.")
    return None


def linear_weights(module):
    return sum(layer.weight.numel() for layer in module.modules() if isinstance(layer, nn.Linear))


class ModelFlops:
    def __init__(self, model, cfg):
        # Exclude unused embeddings and LM heads. Each multiply-add costs two
        # FLOPs, with two more matrix products for the backward pass.
        outer = (
            linear_weights(model.encoder_sequence_model.layers)
            + linear_weights(model.decoder_sequence_model.layers)
            + linear_weights(model.encoder)
            + linear_weights(model.decoder)
            + linear_weights(model.decoder_sequence_model.lm_head)
        )
        length = cfg.context_len
        window = min(length, cfg.window_size)
        pairs = window * length - window * (window - 1) // 2
        # QK and AV each cost 6*d per causal pair, in both outer stacks.
        self.outer_per_context = 6 * length * outer + 24 * cfg.en_layers * cfg.ed_hidden * pairs
        self.inner_per_token = 6 * linear_weights(model.transformer.layers)
        self.inner_per_pair = 12 * cfg.n_layers * cfg.d_hidden

    def __call__(self, boundaries):
        lengths = boundaries.sum(dim=1, dtype=torch.int64)
        pairs = (lengths * (lengths + 1) // 2).sum()
        return (
            self.outer_per_context * lengths.numel()
            + self.inner_per_token * lengths.sum()
            + self.inner_per_pair * pairs
        )


def utilization(flops, seconds, peak):
    achieved = flops / seconds / 1e12
    metrics = {"performance/model_tflops": achieved}
    if peak is not None:
        metrics["performance/mfu"] = achieved / peak
    return metrics
