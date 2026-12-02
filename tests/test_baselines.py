"""Data-free CPU tests for the comparison implementations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cdfm_ldct.baselines.founddiff import load_founddiff, restore_volume
from cdfm_ldct.baselines.i3sb import _iter_index, _source_slice_to_model_range
from cdfm_ldct.baselines.i3sb_volumes import prepare_index, reconstruct
from cdfm_ldct.baselines.native import baseline_loss, build_baseline, restore_baseline


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_local_comparisons_infer_and_train(self):
        transformer = dict(dim=4, num_blocks=(1, 1, 1, 1),
                           heads=(1, 2, 4, 8), num_refinement_blocks=1)
        methods = {
            "red_cnn": dict(features=4),
            "pdf_style_red_cnn": dict(features=4, dose_embed_dim=8),
            "restormer": transformer,
            "amir": transformer,
            "rddm": dict(base_channels=4, channel_mults=(1,), time_embed_dim=8, cond_dim=16,
                         timesteps=4, sampling_timesteps=2),
            "corediff": dict(base_channels=4, time_dim=8, timesteps=4),
        }
        x = torch.rand(1, 1, 2, 24, 24) * 2 - 1
        dose, region = torch.tensor([.10]), torch.tensor([0])
        for key, kwargs in methods.items():
            with self.subTest(method=key):
                model = build_baseline(key, **kwargs)
                loss = baseline_loss(model, x, .9 * x, dose, region)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))
                pred = restore_baseline(model, x[0], .10, patch_size=(2, 24, 24))
                self.assertEqual(pred.shape, x[0].shape)
                self.assertTrue(torch.isfinite(pred).all())

    def test_founddiff_slice_interface(self):
        class IdentityBackend:
            def sample(self, inputs, *, batch_size, last):
                assert batch_size == 1 and last
                assert inputs[0].min() >= 0 and inputs[0].max() <= 1
                return inputs

        source = torch.linspace(-1, 1, 2 * 16 * 18).reshape(1, 2, 16, 18)
        result = restore_volume(IdentityBackend(), source, "cpu", image_size=24)
        torch.testing.assert_close(result, source, atol=1e-6, rtol=0)
        with self.assertRaisesRegex(ValueError, "trusted"):
            load_founddiff(None, None, None, None, "cpu")

    def test_i3sb_slice_round_trip(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            volume = np.linspace(-.9, .9, 3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
            np.save(root / "input.npy", volume, allow_pickle=False)
            manifest = root / "test.jsonl"
            manifest.write_text(json.dumps(dict(case_id="synthetic", region="chest",
                                                doses={"0.1": "input.npy"})) + "\n", encoding="utf-8")
            index = prepare_index(manifest, root / "work", "framework_normalized")
            slices_dir = root / "slices"
            slices_dir.mkdir()
            for row in _iter_index(index):
                np.save(slices_dir / row["name"], _source_slice_to_model_range(row)[0], allow_pickle=False)
            reconstruct(index, slices_dir, root / "outputs")
            recovered = np.load(root / "outputs/synthetic_dose_0p1.npy", allow_pickle=False)
            np.testing.assert_allclose(recovered, volume, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
