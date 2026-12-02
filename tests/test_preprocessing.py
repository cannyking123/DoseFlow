"""Regression tests for the optional CT preprocessing commands."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    all(find_spec(name) is not None
        for name in ("SimpleITK", "pydicom", "scipy", "matplotlib", "tqdm")),
    "optional preprocessing dependencies are not installed",
)
class PreprocessingTest(unittest.TestCase):
    def test_missing_photon_statistics_preserves_aec(self):
        from preprocessing import extract_projection

        views = np.zeros((2, 1, 2), dtype=np.float32)
        metadata = [{"ManufacturerNorm": "SIEMENS", "XrayTubeCurrent_mA": 100}] * 2
        photons = np.full((2, 2), np.nan, dtype=np.float32)
        with TemporaryDirectory() as directory, patch.object(
            extract_projection, "step1_extract_ctpd",
            return_value=(views, metadata, photons, {}),
        ), redirect_stdout(StringIO()):
            extract_projection.process_one_case("unused", directory)
            out = Path(directory) / "step23_out"
            np.testing.assert_array_equal(np.load(out / "aec_scale.npy"), [1.0, 1.0])
            summary = json.loads((out / "step23_summary.json").read_text(encoding="utf-8"))
            self.assertIsNone(summary["n0a_file"])
            self.assertFalse((out / "N0A_from_PS.npy").exists())

    def test_invalid_photon_profiles_are_filled_from_valid_views(self):
        from preprocessing.extract_projection import step3_prepare_N0A_from_photon_stats

        photons = np.array([[10.0, 20.0], [np.nan, 40.0], [30.0, 40.0], [0.0, 0.0]])
        incident, _, info = step3_prepare_N0A_from_photon_stats(photons, n_cols=2)
        np.testing.assert_array_equal(incident, [[10, 20], [20, 30], [30, 40], [20, 30]])
        self.assertEqual(info["num_invalid_rows_filled"], 2)

    def test_single_case_output_directory(self):
        from preprocessing import simulate_ldct

        args = ["simulate_ldct.py", "--case-dir", "inputs", "--output-dir", "outputs"]
        with patch.object(sys, "argv", args), patch.object(
            simulate_ldct, "process_one_case",
        ) as process, redirect_stdout(StringIO()):
            simulate_ldct.main()
            process.assert_called_once_with("inputs", output_dir_override="outputs")
