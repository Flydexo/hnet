import math
import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from mup import set_base_shapes

from hnet.hnet import HNet
from hnet.train_hnet import initialization_settings


class InitializationTest(unittest.TestCase):
    def test_hydra_scaling_is_opt_in(self):
        conf = Path(__file__).resolve().parents[1] / "src/hnet/conf"
        with initialize_config_dir(config_dir=str(conf), version_base="1.3"):
            base = compose(config_name="hnet")
            delta = compose(config_name="hnet", overrides=["model=delta"])
            scaled = compose(config_name="hnet", overrides=["model=delta", "initialization.depth_scaling=true",
                                                            "initialization.std=0.02"])
        self.assertEqual(initialization_settings(base), (None, 1., 1.))
        self.assertEqual(initialization_settings(delta), (None, 1., 1.))
        self.assertEqual(initialization_settings(scaled), (.02, math.sqrt(.5), math.sqrt(.5)))
        HNet(**base.model)
        HNet(**scaled.mup.base)

    @staticmethod
    def model(width=64, use_mup=False):
        return HNet(dict_size=6, context_len=4, ed_hidden=width, en_layers=1,
                    en_heads=4, d_hidden=2*width, n_layers=1, n_heads=4, use_mup=use_mup)

    def test_residual_scaling_changes_only_output_weights(self):
        torch.manual_seed(12)
        model = self.model()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.initialize(e_layer_scaling=.5, layer_scaling=.25)
        for name, param in model.named_parameters():
            scale = 1.
            if name.endswith((".mla.w.weight", ".ffn.w2.weight")):
                scale = .25 if name.startswith("transformer.") else .5
            torch.testing.assert_close(param, before[name]*scale, rtol=0, atol=0)

    def test_std_initialization_preserves_special_matrices(self):
        model = self.model()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.initialize(std=.02)
        for name, param in model.named_parameters():
            if param.ndim != 2 or name.startswith(("encoder.", "decoder.")):
                torch.testing.assert_close(param, before[name], rtol=0, atol=0)
            else:
                self.assertFalse(torch.equal(param, before[name]))
                self.assertLessEqual(param.abs().max().item(), .060001)

    def test_mup_initialization_scales_hidden_weights_not_embeddings_or_readouts(self):
        torch.manual_seed(23)
        base, wider = self.model(), self.model(128)
        model = self.model(128, use_mup=True)
        set_base_shapes(model, base=base, delta=wider, rescale_params=False)
        model.initialize(std=.02)
        # Truncation at three standard deviations reduces measured std slightly.
        expected_std = .02 * .9866
        for name, param in model.named_parameters():
            if not name.startswith(("encoder_sequence_model.", "transformer.", "decoder_sequence_model.")) or param.ndim != 2:
                continue
            scale = param.infshape.width_mult()**-.5 if param.infshape.ninf() == 2 else 1.
            self.assertLessEqual(param.abs().max().item(), .06*scale + 1e-6)
            if param.numel() >= 512:
                self.assertAlmostEqual(param.std().item() / (expected_std * scale), 1., delta=.12)
        torch.testing.assert_close(model.encoder.q.weight, torch.eye(128))
        torch.testing.assert_close(model.encoder.k.weight, torch.eye(128))
        self.assertEqual(model.decoder.linear.weight.count_nonzero().item(), 0)
