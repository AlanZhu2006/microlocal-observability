from __future__ import annotations

import unittest

import torch

from microlocal_observability.camera import CameraBatch
from microlocal_observability.renderer import RenderBatch
from microlocal_observability.scene import GaussianScene
from microlocal_observability.vjp import (
    projected_overlap_order_margins,
    vjp_sketch_bank,
)


class LinearRenderer:
    name = "linear_test"

    def __init__(self, matrix: torch.Tensor) -> None:
        self.matrix = matrix

    def render(self, scene: GaussianScene, cameras: CameraBatch) -> RenderBatch:
        observation = self.matrix @ scene.means.reshape(-1)
        return RenderBatch(
            rgb=observation,
            alpha=torch.ones(1, dtype=observation.dtype),
            observation=observation,
        )


def dummy_cameras() -> CameraBatch:
    return CameraBatch(
        viewmats=torch.eye(4).unsqueeze(0),
        intrinsics=torch.eye(3).unsqueeze(0),
        eyes=torch.zeros((1, 3)),
        labels=("test",),
        width=1,
        height=1,
    )


def dummy_scene() -> GaussianScene:
    return GaussianScene(
        means=torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.2, -0.1]]),
        quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        scales=torch.full((2, 3), 0.1),
        opacities=torch.full((2,), 0.5),
        colors=torch.full((2, 3), 0.5),
    )


class SharedVJPSketchTest(unittest.TestCase):
    def test_full_and_diagonal_use_the_same_gradient_rows(self) -> None:
        matrix = torch.arange(42, dtype=torch.float32).reshape(7, 6) / 17.0
        renderer = LinearRenderer(matrix)
        scene = dummy_scene()
        modes = torch.tensor(
            [
                [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ]
        )
        residuals = torch.stack((matrix @ modes[0].reshape(-1), matrix @ modes[1].reshape(-1)))
        bank = vjp_sketch_bank(
            renderer,
            scene,
            dummy_cameras(),
            modes,
            samples=8,
            seed=91,
            residuals=residuals,
        )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(91)
        expected_gradients = []
        expected_residual_projections = []
        for _ in range(8):
            signs = 2.0 * torch.randint(0, 2, (7,), generator=generator) - 1.0
            expected_gradients.append((matrix.transpose(0, 1) @ signs).reshape(2, 3))
            expected_residual_projections.append(residuals @ signs)
        gradients = torch.stack(expected_gradients)
        expected_q = torch.einsum("knd,mnd->km", gradients.double(), modes.double())
        expected_diagonal = torch.einsum(
            "knd,mnd->km", gradients.double().square(), modes.double().square()
        )

        torch.testing.assert_close(bank.gradient_sketches, gradients)
        torch.testing.assert_close(bank.mode_projections, expected_q)
        torch.testing.assert_close(bank.full_mode_samples, expected_q.square())
        torch.testing.assert_close(bank.diagonal_mode_samples, expected_diagonal)
        torch.testing.assert_close(
            bank.residual_projections,
            torch.stack(expected_residual_projections).double(),
        )

    def test_overlap_margin_uses_only_projected_overlap_pairs(self) -> None:
        cameras = dummy_cameras()
        modes = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
        render = RenderBatch(
            rgb=torch.zeros(1),
            alpha=torch.zeros(1),
            observation=torch.zeros(1),
            meta={
                "radii": torch.tensor([[1.0, 1.0]]),
                "means2d": torch.tensor([[[0.0, 0.0], [0.5, 0.0]]]),
                "depths": torch.tensor([[1.0, 1.2]]),
            },
        )
        margins = projected_overlap_order_margins(
            render,
            cameras,
            modes,
            support_factor=1.0,
        )
        self.assertEqual(margins.total_overlap_pairs, 1)
        torch.testing.assert_close(
            margins.finite_margins_by_mode[0],
            torch.tensor([0.1], dtype=torch.float64),
        )


if __name__ == "__main__":
    unittest.main()
