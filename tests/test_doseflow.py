"""Synthetic CPU tests (no CT scans or checkpoints required)."""

from pathlib import Path
import tempfile
import unittest

import torch

from cdfm_ldct.data.volumes import select_auxiliary
from cdfm_ldct.doseflow import COORDINATE, TRAIN_DOSES, build_model, integrate, joint_loss, restore
from cdfm_ldct.metrics.scoring import score_volume


class DoseFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_coordinate_extrapolation_and_signed_heun(self):
        s = COORDINATE.dose_to_s_tensor(torch.tensor([0.05, 0.10, 0.50, 1.0]))
        self.assertGreater(float(s[0]), 1.0)
        torch.testing.assert_close(s[[1, 3]], torch.tensor([1.0, 0.0]))
        state = torch.zeros(4, 1, 2, 2, 2)
        calls = []

        def field(x, time, _):
            calls.append(time)
            return torch.ones_like(x)

        pred = integrate(field, state, s, torch.zeros(4, dtype=torch.long))
        self.assertEqual(len(calls), 8)
        torch.testing.assert_close(pred, -s.view(4, 1, 1, 1, 1).expand_as(pred))

    def test_auxiliary_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            bank = {d: Path(folder) / f"input-{d}.npy" for d in TRAIN_DOSES}
            for q in (0.06, 0.10, 0.20, 0.40, 0.95):
                self.assertEqual([d for d, _ in select_auxiliary(q, bank)], [0.17, 0.25, 0.50])
            self.assertEqual([d for d, _ in select_auxiliary(0.50, bank)], [0.10, 0.17, 0.25])
            self.assertEqual([d for d, _ in select_auxiliary(0.17, bank)], [0.10, 0.25, 0.50])
            with self.assertRaises(ValueError):
                select_auxiliary(0.50, {0.25: bank[0.25]})

    def test_train_and_restore_both_variants(self):
        x = torch.rand(1, 1, 8, 8, 8) * 2.0 - 1.0
        y = 0.7 * x
        for variant in ("s", "m"):
            with self.subTest(variant=variant):
                model = build_model(variant)
                bank = [x[0] * (1.0 + d) / 1.5 for d in TRAIN_DOSES] if variant == "m" else []
                arr = torch.stack(bank).unsqueeze(0) if bank else None
                doses = torch.tensor([TRAIN_DOSES]) if bank else None
                losses = joint_loss(model, x, y, torch.tensor([0.25]), torch.tensor([0]), arr, doses)
                self.assertTrue(all(bool(torch.isfinite(loss)) for loss in losses))
                sum(losses).backward()
                self.assertTrue(bool(torch.isfinite(model.out_conv.weight.grad).all()))
                result = restore(model, x[0], 0.25, "chest",
                                 [(TRAIN_DOSES[i], bank[i]) for i in (0, 1, 3)] if bank else (),
                                 patch_size=(8, 8, 8), amp=False)
                self.assertEqual(result.shape, x[0].shape)
                self.assertTrue(bool(torch.isfinite(result).all()))

    def test_metric_identity(self):
        image = torch.linspace(-1, 1, 20 * 14 * 14).reshape(1, 20, 14, 14)
        result = score_volume(image, image)
        self.assertEqual(result["mae_hu"], 0.0)
        self.assertAlmostEqual(result["ssim"], 1.0, places=6)
        self.assertGreater(result["psnr"], 100.0)


if __name__ == "__main__":
    unittest.main()
