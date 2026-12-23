import unittest

import torch

from train.model.losses import compute_direct_trajectory_losses, compute_v3_losses


class V3LossTest(unittest.TestCase):
    def test_direct_trajectory_uses_only_complete_waypoint_supervision(self):
        waypoint = torch.zeros(2, 3, 3, requires_grad=True)
        target = torch.ones_like(waypoint)
        losses = compute_direct_trajectory_losses(
            waypoint_pred=waypoint,
            waypoint_target=target,
            target_valid_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]),
            trajectory_loss_mask=torch.tensor([1, 0]),
            weights={"waypoint": 2.0},
        )
        self.assertEqual(set(losses), {"action_loss", "waypoint_loss", "total_loss"})
        self.assertAlmostEqual(float(losses["waypoint_loss"]), 0.5)
        self.assertAlmostEqual(float(losses["total_loss"].detach()), 1.0)
        losses["total_loss"].backward()
        self.assertIsNotNone(waypoint.grad)

    def test_perfect_prediction_is_zero(self):
        waypoint = torch.zeros(2, 3, 3, requires_grad=True)
        scale = torch.tensor([0.5, 1.0], requires_grad=True)
        residual = torch.zeros(2, 3, 3, requires_grad=True)
        losses = compute_v3_losses(
            waypoint_pred=waypoint,
            waypoint_target=torch.zeros_like(waypoint),
            scale_pred=scale,
            scale_target=scale.detach().clone(),
            residual_pred=residual,
            residual_target=torch.zeros_like(residual),
            target_valid_mask=torch.ones(2, 3),
            trajectory_loss_mask=torch.ones(2),
            reaction_loss_mask=torch.ones(2),
            weights={},
        )
        self.assertEqual(float(losses["action_loss"].detach()), 0.0)

    def test_setup_masks_scale_loss(self):
        waypoint = torch.zeros(1, 2, 3, requires_grad=True)
        scale = torch.tensor([0.0], requires_grad=True)
        residual = torch.zeros(1, 2, 3, requires_grad=True)
        losses = compute_v3_losses(
            waypoint_pred=waypoint,
            waypoint_target=torch.zeros_like(waypoint),
            scale_pred=scale,
            scale_target=torch.ones(1),
            residual_pred=residual,
            residual_target=torch.zeros_like(residual),
            target_valid_mask=torch.ones(1, 2),
            trajectory_loss_mask=torch.ones(1),
            reaction_loss_mask=torch.zeros(1),
            weights={"residual_norm": 0.0, "residual_smooth": 0.0},
        )
        self.assertEqual(float(losses["scale_loss"]), 0.0)

    def test_invalid_future_is_ignored(self):
        waypoint = torch.tensor([[[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]]], requires_grad=True)
        residual = torch.zeros_like(waypoint, requires_grad=True)
        losses = compute_v3_losses(
            waypoint_pred=waypoint,
            waypoint_target=torch.zeros_like(waypoint),
            scale_pred=torch.ones(1, requires_grad=True),
            scale_target=torch.ones(1),
            residual_pred=residual,
            residual_target=torch.zeros_like(residual),
            target_valid_mask=torch.tensor([[1.0, 0.0]]),
            trajectory_loss_mask=torch.ones(1),
            reaction_loss_mask=torch.ones(1),
            weights={"residual_norm": 0.0, "residual_smooth": 0.0},
        )
        self.assertEqual(float(losses["waypoint_loss"]), 0.0)


if __name__ == "__main__":
    unittest.main()
