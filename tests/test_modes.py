from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the local CPU environment")
class ModeTest(unittest.TestCase):
    def test_mode_has_unit_per_gaussian_rms_and_zero_tangent_components(self) -> None:
        from microlocal_observability.modes import coherent_normal_mode
        from microlocal_observability.scene import make_panel_scene

        scene = make_panel_scene(
            rows=10,
            columns=10,
            extent=1.6,
            scale_fraction=0.7,
            opacity=0.8,
            device=torch.device("cpu"),
        )
        mode = coherent_normal_mode(
            scene.means,
            orientation_deg=30.0,
            carrier_cycles=3.0,
            window_sigma=0.22,
            extent=1.6,
        )
        rms = torch.sqrt(torch.mean(torch.sum(mode.vectors.square(), dim=-1)))
        self.assertAlmostEqual(float(rms), 1.0, places=5)
        self.assertEqual(float(mode.vectors[:, :2].abs().max()), 0.0)
        self.assertLess(abs(float(mode.vectors[:, 2].mean())), 1e-5)


if __name__ == "__main__":
    unittest.main()
