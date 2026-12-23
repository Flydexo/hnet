# Ampere validation

Both [A10G](https://huggingface.co/jobs/flydexo/6b2bc0a1b24e6835cb61909e) and [A100](https://huggingface.co/jobs/flydexo/6b2bc14cb24e6835cb61913d) jobs completed using PyTorch 2.9.1 + CUDA 12.8. The [test script](tests/ampere.sh) runs in the development image named in the guide. It installs build dependencies, so use a disposable container.

## Throughput

These are short synthetic byte runs, with 512 positions per window. Training includes forward, backward, clipping, fused AdamW and data loading. Numbers use the final 10 updates of 30 at peak LR 0.0003 with default dynamic packing. Forward uses 50 timed iterations after 5 warmups with resident inputs and the same weights from the batch-32 run. Each row represents a separate training budget. The figures measure speed only.

| GPU | Batch | Training bytes/s | Forward bytes/s |
|---|---:|---:|---:|
| A10G | 32 | 841,773 | 3,248,110 |
| A10G | 128 | 1,046,437 | 3,262,708 |
| A100 | 32 | 816,339 | 4,589,057 |
| A100 | 128 | 2,036,728 | 6,632,720 |

Single-stream cached decoding with supplied tokens over 64 steps ran at 355 bytes/s on A10G and 370 on A100. Sampling and file I/O are excluded. The router picked 25 chunks in both cases.

### Choosing graph capacity

A separate run compared dynamic packing with `graph=0.625` at fixed batch, data, initialization and schedule. The last five steps of 15 at batch 32 reached 781k versus 701k bytes/s on A10G and 793k versus 1.16M on A100. At batch 8 on A100 the last ten steps of 30 reached 177k versus 657k. Try dynamic packing first on A10G and graph replay for small batches on A100. Compare your own throughput, compression and fallback counter. The routing rate affects the cost of the inner transformer.

The first update loss matched for both graph modes on each GPU. Forcing `graph=0.01` exercised eager recomputation on all 15 steps, with no dropped examples. Across logged intervals the graph and forced-fallback losses differed from dynamic packing by less than 0.0001. CUDA reductions can vary across launches.

## Numerical comparison

[parity.py](tests/parity.py) loads identical Python weights including nonzero skip and dimension-expansion parameters, evaluates three sequences including a single-chunk case, differentiates the combined loss and applies one clipped AdamW update. FP32 uses 257 positions to cross the outer attention window. BF16 uses 512. The original Python HNet uses the attention adapter described in the [guide](README.md). These runs do not independently validate the third-party FlashAttention wheel.

| GPU | Precision | Boundary mismatches | Max absolute logit error | Absolute loss error | Relative gradient L2 | Relative update L2 |
|---|---|---:|---:|---:|---:|---:|
| A10G | FP32 | 0/771 | 1.07e-6 | 0 | 3.78e-7 | 3.55e-5 |
| A100 | FP32 | 0/771 | 9.54e-7 | 9.54e-7 | 4.96e-7 | 4.07e-5 |
| A10G | BF16 | 0/1536 | 0.015625 | 7.49e-5 | 0.00627 | 0.08470 |
| A100 | BF16 | 0/1536 | 0.015625 | 2.67e-5 | 0.00394 | 0.05848 |

Relative errors divide the norm of the difference by the norm of the Python gradient or native parameter change. The largest individual BF16 update difference was approximately 0.010 at LR 0.005. AdamW can amplify sign changes in small gradients. Use FP32 for close numerical comparisons. Threshold decisions can diverge on other inputs.

The first BF16 implementation rounded only after multiplying the SiLU result by the value. It flipped 3 decisions on A10G and 2 on A100, with peak logit error 2.375. The corrected kernels restore intermediate BF16 rounding and separate rotary products. The same test thresholds then passed on both GPUs.

The FP32 cache test compared a prefilled prefix plus incremental decoding with the full sequence and found maximum logit errors of 1.08e-6 or less. All original FP32 state tensors survived native import and export bit-for-bit. The CPU workflow test also verified byte-identical exported weights after stopping and resuming mid-epoch.
