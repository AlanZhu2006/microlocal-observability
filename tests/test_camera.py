from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in the local CPU environment")
class CameraTest(unittest.TestCase):
    def test_origin_is_in_front_of_center_camera(self) -> None:
        from microlocal_observability.camera import make_camera_batch

        cameras = make_camera_batch(
            [{"label": "front", "azimuth_deg": 0.0, "elevation_deg": 0.0}],
            width=64,
            height=64,
            fov_deg=50.0,
            radius=3.0,
            device=torch.device("cpu"),
        )
        origin = torch.tensor([0.0, 0.0, 0.0, 1.0])
        camera_origin = cameras.viewmats[0] @ origin
        self.assertAlmostEqual(float(camera_origin[0]), 0.0, places=6)
        self.assertAlmostEqual(float(camera_origin[1]), 0.0, places=6)
        self.assertAlmostEqual(float(camera_origin[2]), 3.0, places=6)

    def test_camera_batch_concatenation_preserves_labels(self) -> None:
        from microlocal_observability.camera import make_camera_batch

        kwargs = dict(width=32, height=32, fov_deg=50.0, radius=3.0, device=torch.device("cpu"))
        first = make_camera_batch([{"label": "a", "azimuth_deg": 0.0}], **kwargs)
        second = make_camera_batch([{"label": "b", "azimuth_deg": 20.0}], **kwargs)
        combined = first.concatenate(second)
        self.assertEqual(combined.labels, ("a", "b"))
        self.assertEqual(len(combined), 2)


if __name__ == "__main__":
    unittest.main()
