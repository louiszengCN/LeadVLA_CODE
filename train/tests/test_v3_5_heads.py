import unittest

import torch

from train.model.v3_5_heads import V35AuxiliaryHeads
from train.model.v3_5_losses import compute_v3_5_auxiliary_losses


class V35HeadsTest(unittest.TestCase):
    def test_legacy_shapes_and_zero_initialized_fusion(self):
        module = V35AuxiliaryHeads(
            hidden_size=32,
            auxiliary_hidden_size=8,
            fusion_mode=V35AuxiliaryHeads.LEGACY_SHARED_FUSION,
        )
        queries = torch.randn(2, 24, 32)
        output = module(queries)
        self.assertEqual(tuple(output["target_bbox_pred"].shape), (2, 4))
        self.assertEqual(tuple(output["target_observation_logits"].shape), (2, 4))
        self.assertEqual(tuple(output["formation_state_logits"].shape), (2, 3))
        torch.testing.assert_close(output["fused_action_queries"], queries)
        torch.testing.assert_close(output["action_fusion_delta"], torch.zeros(2, 32))

    def test_final_fusion_keeps_scale_on_v3_and_changes_only_residual(self):
        module = V35AuxiliaryHeads(
            hidden_size=32,
            auxiliary_hidden_size=8,
            fusion_mode=V35AuxiliaryHeads.RESIDUAL_SEMANTIC_FUSION,
        )
        queries = torch.randn(2, 24, 32)
        output = module(queries)
        self.assertEqual(tuple(output["fusion_input"].shape), (2, 6))
        torch.testing.assert_close(output["scale_action_queries"], queries)
        torch.testing.assert_close(output["residual_action_queries"], queries)
        torch.testing.assert_close(output["residual_fusion_delta"], torch.zeros(2, 32))

        with torch.no_grad():
            module.residual_fusion[-1].weight.fill_(0.01)
        changed = module(queries)
        torch.testing.assert_close(changed["scale_action_queries"], queries)
        self.assertFalse(torch.equal(changed["residual_action_queries"], queries))

    def test_final_action_gradient_reaches_only_lateral_and_formation_heads(self):
        module = V35AuxiliaryHeads(
            hidden_size=16,
            auxiliary_hidden_size=8,
            fusion_mode=V35AuxiliaryHeads.RESIDUAL_SEMANTIC_FUSION,
        )
        with torch.no_grad():
            module.residual_fusion[-1].weight.normal_(mean=0.0, std=0.01)
        queries = torch.randn(2, 4, 16, requires_grad=True)
        output = module(queries)
        output["residual_action_queries"].square().mean().backward()

        self.assertIsNotNone(module.lateral_head.weight.grad)
        self.assertIsNotNone(module.formation_head.weight.grad)
        self.assertIsNone(module.bbox_head.weight.grad)
        self.assertIsNone(module.distance_head.weight.grad)
        self.assertIsNone(module.observation_head.weight.grad)
        self.assertIsNone(module.motion_head.weight.grad)

    def test_auxiliary_only_mode_never_modifies_action_queries(self):
        module = V35AuxiliaryHeads(
            hidden_size=16,
            auxiliary_hidden_size=8,
            fusion_mode=V35AuxiliaryHeads.NO_FUSION,
        )
        queries = torch.randn(2, 4, 16, requires_grad=True)
        output = module(queries)
        torch.testing.assert_close(output["scale_action_queries"], queries)
        torch.testing.assert_close(output["residual_action_queries"], queries)
        torch.testing.assert_close(output["residual_fusion_delta"], torch.zeros(2, 16))
        self.assertEqual(tuple(output["fusion_input"].shape), (2, 0))

        output["residual_action_queries"].square().mean().backward()
        self.assertIsNone(module.bbox_head.weight.grad)
        self.assertIsNone(module.lateral_head.weight.grad)
        self.assertIsNone(module.distance_head.weight.grad)
        self.assertIsNone(module.observation_head.weight.grad)
        self.assertIsNone(module.motion_head.weight.grad)
        self.assertIsNone(module.formation_head.weight.grad)

    def test_rejects_unknown_fusion_mode(self):
        with self.assertRaises(ValueError):
            V35AuxiliaryHeads(hidden_size=16, fusion_mode="unknown")

    def test_masked_losses_backward(self):
        module = V35AuxiliaryHeads(hidden_size=16, auxiliary_hidden_size=8)
        predictions = module(torch.randn(2, 4, 16, requires_grad=True))
        targets = {
            "target_bbox": torch.zeros(2, 4),
            "bbox_valid_mask": torch.tensor([1.0, 0.0]),
            "target_lateral_gt": torch.tensor([0, 2]),
            "target_distance_relation_gt": torch.tensor([1, 0]),
            "spatial_valid_mask": torch.tensor([1.0, 0.0]),
            "target_observation_gt": torch.tensor([0, 3]),
            "observation_valid_mask": torch.ones(2),
            "target_motion_gt": torch.tensor([0, 2]),
            "motion_valid_mask": torch.zeros(2),
            "formation_state_gt": torch.tensor([0, 1]),
            "formation_valid_mask": torch.zeros(2),
        }
        losses = compute_v3_5_auxiliary_losses(predictions=predictions, targets=targets, weights={})
        losses["auxiliary_loss"].backward()
        self.assertTrue(torch.isfinite(losses["auxiliary_loss"]))
        self.assertEqual(float(losses["motion_loss"]), 0.0)
        self.assertEqual(float(losses["formation_loss"]), 0.0)
        self.assertIsNotNone(module.observation_head.weight.grad)


if __name__ == "__main__":
    unittest.main()
