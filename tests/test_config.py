from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    def test_e3_config_has_unique_candidate_labels(self) -> None:
        config = json.loads((ROOT / "configs/e3_panel.json").read_text(encoding="utf-8"))
        labels = [row["label"] for row in config["cameras"]["candidate_views"]]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertGreaterEqual(len(config["modes"]["orientations_deg"]), 4)
        self.assertGreater(config["fisher"]["hutchinson_samples"], 0)

    def test_preregistered_thresholds_are_nontrivial(self) -> None:
        config = json.loads((ROOT / "configs/e3_panel.json").read_text(encoding="utf-8"))
        gates = config["gates"]
        self.assertGreaterEqual(gates["directional_ratio_min"], 2.0)
        self.assertLessEqual(gates["matched_diagonal_relative_max"], 0.05)
        self.assertGreaterEqual(gates["mode_aware_rmse_improvement_min"], 0.10)

    def test_e3_v2_preserves_scene_camera_and_mode_contract(self) -> None:
        v1 = json.loads((ROOT / "configs/e3_panel.json").read_text(encoding="utf-8"))
        v2 = json.loads((ROOT / "configs/e3_v2_vjp.json").read_text(encoding="utf-8"))
        for key in ("image", "scene", "cameras", "modes"):
            self.assertEqual(v2[key], v1[key], key)
        self.assertNotIn("derivative_epsilon", v2["vjp"])
        self.assertEqual(v2["vjp"]["probe_distribution"], "rademacher")
        self.assertNotEqual(
            v2["vjp"]["selection_seed_offset"],
            v2["vjp"]["evaluation_seed_offset"],
        )

    def test_e3_v2_terminal_thresholds_are_locked(self) -> None:
        config = json.loads(
            (ROOT / "configs/e3_v2_vjp.json").read_text(encoding="utf-8")
        )
        self.assertEqual(config["vjp"]["prefix_samples"], [64, 128, 256])
        self.assertEqual(config["vjp"]["samples_per_bank"], 256)
        gates = config["gates"]
        self.assertLessEqual(gates["matched_diagonal_relative_max"], 0.05)
        self.assertGreaterEqual(gates["matched_full_ratio_min"], 2.0)
        self.assertGreaterEqual(gates["mode_aware_rmse_improvement_min"], 0.10)
        self.assertEqual(gates["order_valid_mode_fraction_min"], 1.0)

    def test_frozen_cpu_baselines_all_pass(self) -> None:
        result_dir = ROOT / "experiments/results/baseline"
        for filename, key in (
            ("e0_phase_observability.json", "e0_pass"),
            ("e1_alpha_renderer_jacobian.json", "e1_pass"),
            ("e2_deformation_modes.json", "e2_pass"),
        ):
            result = json.loads((result_dir / filename).read_text(encoding="utf-8"))
            self.assertTrue(result[key], filename)


if __name__ == "__main__":
    unittest.main()
