import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch import nn

from hnet import train_hnet as train


class Rows(list):
    column_names = ["input_ids"]

    def filter(self, *args):
        return self

    def select(self, indices):
        return Rows(self[i] for i in indices)

    def map(self, *args, **kwargs):
        return self

    def with_format(self, *args):
        return self

    def shuffle(self, *, seed):
        return self


class TinyModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = nn.Embedding(64, 6)
        self.encoder_sequence_model = nn.ModuleDict({"norm": nn.LayerNorm(6)})
        self.transformer = nn.ModuleDict({"norm": nn.LayerNorm(6)})
        self.seen = []

    def forward(self, ids, metrics=None):
        if self.training:
            self.seen.append(ids[0, 0].item())
        x = self.encoder_sequence_model.norm(self.encoder(ids))
        y = self.transformer.norm(x)
        p = y[..., 0].sigmoid()
        return y, p, torch.ones_like(ids)


class TokenAblation(unittest.TestCase):
    def test_schedule(self):
        ends = train.ablation_endpoints(10000, 1000, 100, 1000)
        self.assertEqual([n - 100 for n in ends], list(range(1900, 10000, 1000)))

    def test_disjoint_branches(self):
        # Budgets 20 and 30 with two decay updates each. Compare the final
        # model to uninterrupted training that skips the first branch's rows.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = OmegaConf.create(dict(
                seed=0, device="cpu", model=dict(context_len=2),
                optimizer=dict(lr=.003, beta1=.9, beta2=.95, weight_decay=.05, steps=30,
                               warmup=1/3, lr_decay=2/30, ablation_interval=10, test_steps=1),
                loss=dict(compression_ratio=3, ratio_loss_coefficient=.03),
                data=dict(name="fake", train_split="train", test_split="test",
                          shuffle_seed=17, batch_size=1, num_proc=1, num_workers=0),
                compilation=dict(enabled=False), profiling=dict(enabled=False),
                trackio=dict(project="test", run_name="test"), checkpoint_path="model.pt"))
            rows = Rows({"input_ids": torch.tensor([i, 1])} for i in range(32))
            model = TinyModel()
            def run():
                with patch.object(train, "load_dataset", return_value=rows), \
                     patch.object(rows, "shuffle", wraps=rows.shuffle) as shuffle, \
                     patch.object(train, "HNet", return_value=model), \
                     patch.object(train, "get_original_cwd", return_value=folder), \
                     patch.object(train, "trackio") as tracker:
                    train.main.__wrapped__(cfg)
                    if not cfg.get("resume_pre_decay"):
                        shuffle.assert_called_once_with(seed=cfg.data.shuffle_seed)
                    return tracker.log.call_args_list

            initial = {k: v.clone() for k, v in model.state_dict().items()}
            logs = run()
            self.assertEqual(logs[0].kwargs["step"], 1)
            self.assertIn("train/cross_entropy", logs[0].args[0])
            self.assertIn("routing/boundary_fraction", logs[0].args[0])
            self.assertEqual(model.seen, list(range(32)))
            self.assertEqual([(c.kwargs["step"], c.args[0]["ablation/budget_steps"])
                              for c in logs if "test/cross_entropy" in c.args[0]],
                             [(20, 20), (32, 30)])
            self.assertAlmostEqual(next(c.args[0]["train/lr"] for c in logs
                                        if c.kwargs["step"] == 20 and "train/lr" in c.args[0]),
                                   .003 * (1 - math.sqrt(.5)))
            for name, step in [("pre-decay-18", 18), ("pre-decay-28", 28),
                               ("model-20", 20), ("model", 30)]:
                state = torch.load(root / f"{name}.pt", weights_only=True)
                self.assertEqual(state["scheduler"]["last_epoch"], step)
                self.assertEqual(state["step"], step)
            rows.pop()
            with self.assertRaisesRegex(ValueError, "distinct training rows"):
                run()
            rows.append({"input_ids": torch.tensor([31, 1])})
            del rows[18:20]
            model.load_state_dict(initial)
            cfg.optimizer.ablation_interval = 0
            run()
            torch.testing.assert_close(model.state_dict(), state["model"], rtol=0, atol=0)

            cfg.trackio.log_training = False
            model.load_state_dict(initial)
            logs = run()
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0].kwargs["step"], 30)
            self.assertIn("val/cross_entropy", logs[0].args[0])
            torch.testing.assert_close(model.state_dict(), state["model"], rtol=0, atol=0)
            cfg.trackio.log_training = True

            # Resume the first pre-decay state on fresh rows. Its original
            # 20-step endpoint must no longer change the LR at step 20.
            rows = Rows({"input_ids": torch.tensor([i, 1])} for i in range(32))
            cfg.resume_pre_decay = str(root / "pre-decay-18.pt")
            cfg.data.skip_filtered_prefix = 20
            cfg.optimizer.warmup = 0
            model.seen.clear()
            logs = run()
            self.assertEqual(model.seen, list(range(20, 32)))
            self.assertEqual([(c.kwargs["step"], c.args[0]["train/lr"]) for c in logs
                              if "train/lr" in c.args[0]][:2], [(19, .003), (20, .003)])
            torch.testing.assert_close(model.state_dict(), state["model"], rtol=0, atol=0)
            cfg.data.skip_filtered_prefix = 21
            with self.assertRaisesRegex(ValueError, "fresh rows"):
                run()
