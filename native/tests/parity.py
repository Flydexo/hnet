"""Compare the C++ binary against the repository model, without using it at runtime."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import torch
from torch.nn import functional as F
from mup import set_base_shapes
from safetensors.torch import load_file, save_file

from hnet.hnet import HNet


def install_adapter():
    # The original module imports flash_attn lazily. Use independent masked
    # SDPA on CPU and the bundled ATen flash operator on CUDA BF16.
    mod = types.ModuleType("flash_attn")

    def attention(x, causal, softmax_scale, window_size=(-1, 0), cu=None, t=None):
        assert causal
        q, k, v = x.unbind(-3)
        if x.is_cuda and x.dtype == torch.bfloat16:
            n = t or x.size(1)
            return torch.ops.aten._flash_attention_forward(
                q,
                k,
                v,
                cu,
                cu,
                n,
                n,
                0.0,
                True,
                False,
                scale=softmax_scale,
                window_size_left=window_size[0],
                window_size_right=0,
            )[0]
        if cu is not None:
            rows = x.split(cu.diff().tolist())
            return torch.cat(
                [attention(row[None], True, softmax_scale)[0] for row in rows]
            )
        n = x.size(1)
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).tril()
        if window_size[0] >= 0:
            mask = mask.triu(-window_size[0])
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            mask,
            scale=softmax_scale,
        ).transpose(1, 2)

    def rotary(x, cos, sin, *, cu_seqlens, **kwargs):
        if cu_seqlens is not None:
            pos = torch.arange(len(x), device=x.device) - torch.repeat_interleave(
                cu_seqlens[:-1], cu_seqlens.diff(), output_size=len(x)
            )
            c, s = cos[pos], sin[pos]
        else:
            c, s = cos[: x.size(1)], sin[: x.size(1)]
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
        u, v = x[..., ::2].float(), x[..., 1::2].float()
        return torch.stack((u * c - v * s, u * s + v * c), -1).flatten(-2).to(x.dtype)

    mod.flash_attn_qkvpacked_func = attention
    mod.flash_attn_varlen_qkvpacked_func = lambda x, cu, t, **kw: attention(
        x, cu=cu, t=t, **kw
    )
    sys.modules["flash_attn"] = mod
    rot = types.ModuleType("flash_attn.layers.rotary")
    rot.apply_rotary_emb = rotary
    sys.modules[rot.__name__] = rot


def compare(args, path):
    torch.manual_seed(7)
    torch.set_num_threads(4)
    if not args.external_flash:
        install_adapter()
    model = HNet(256, args.context, 64, 4, 4, 128, 8, 8, args.window, use_mup=True)
    set_base_shapes(model, None, rescale_params=False)
    with torch.no_grad():
        model.decoder.linear.weight.normal_(0, 0.02)
        model.increase_dim.vector.normal_(0, 0.01)
    weights = path / "original.safetensors"
    save_file(model.state_dict(), weights)
    cmd = [
        args.binary,
        "probe",
        f"context_len={args.context}",
        f"window_size={args.window}",
        f"init={weights}",
        f"out={path}",
        f"length={args.length}",
        f"device={args.device}",
        f"cache={int(args.cache)}",
        f"bf16={int(args.bf16)}",
    ]
    subprocess.run(cmd, check=True)
    subprocess.run(
        [
            args.binary,
            "export",
            f"init={weights}",
            f"output={path}/roundtrip.safetensors",
        ],
        check=True,
    )
    roundtrip = load_file(path / "roundtrip.safetensors")
    assert all(torch.equal(t, roundtrip[k]) for k, t in model.state_dict().items())
    model.load_state_dict(roundtrip, strict=True)
    model.to(args.device)
    result = load_file(path / "probe.safetensors")
    ids = result["ids"].long().to(args.device)
    with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16):
        logits, p, b = model(ids)
        loss = F.cross_entropy(logits.float().flatten(0, 1), ids.roll(-1, 1).flatten())
        prob, freq = p.mean(1), b.float().mean(1)
        loss = loss + 0.03 * 1.5 * (2 * prob * freq + (1 - prob) * (1 - freq)).mean()
    loss.backward()
    grads = load_file(path / "grad.safetensors")
    named = dict(model.named_parameters())
    assert set(grads) == {k for k, w in named.items() if w.grad is not None}

    def flat(d):
        return torch.cat([d[k].detach().cpu().flatten() for k in sorted(d)])

    g = flat({k: named[k].grad for k in grads})
    diff = g - flat(grads)
    optimizer = torch.optim.AdamW(
        [
            {"params": [w for w in named.values() if w.ndim > 1], "weight_decay": 0.05},
            {"params": [w for w in named.values() if w.ndim == 1], "weight_decay": 0.0},
        ],
        lr=0.005,
        betas=(0.9, 0.95),
        fused=True,
    )
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    actual = load_file(path / "updated.safetensors")
    delta = flat(actual) - flat(model.state_dict())
    metrics = {
        "boundary_mismatches": int((result["b"] != b.cpu()).sum()),
        "probability_max": (p.detach().cpu() - result["p"]).abs().max().item(),
        "logits_max": (logits.detach().cpu() - result["logits"]).abs().max().item(),
        "loss_abs": abs(loss.item() - result["loss"].item()),
        "gradient_max": diff.abs().max().item(),
        "gradient_relative_l2": (diff.norm() / g.norm()).item(),
        "update_max": delta.abs().max().item(),
        "update_relative_l2": (
            delta.norm() / (flat(actual) - flat(roundtrip)).norm()
        ).item(),
    }
    if args.cache:
        metrics["cache_max"] = (
            (result["cached"] - result["logits"][1]).abs().max().item()
        )
    print(json.dumps(metrics), flush=True)
    assert metrics["boundary_mismatches"] == 0
    assert metrics["probability_max"] < (0.01 if args.bf16 else 1e-5)
    assert metrics["logits_max"] < (0.05 if args.bf16 else 2e-5)
    assert metrics["loss_abs"] < (0.01 if args.bf16 else 1e-5)
    assert metrics["gradient_relative_l2"] < (0.05 if args.bf16 else 5e-5)
    assert metrics["update_relative_l2"] < (0.2 if args.bf16 else 0.002)
    if args.cache:
        assert metrics["cache_max"] < (0.06 if args.bf16 else 3e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="native/build/hnet")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--length", default=512, type=int)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--external-flash", action="store_true")
    parser.add_argument("--cache", action="store_true")
    with tempfile.TemporaryDirectory() as tmp:
        compare(parser.parse_args(), Path(tmp))
