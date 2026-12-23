import unittest

import torch

from train.validation_v3_5 import _bbox_iou_cxcywh


class V35ValidationTest(unittest.TestCase):
    def test_bbox_iou(self):
        target = torch.tensor([[0.5, 0.5, 0.4, 0.2]])
        torch.testing.assert_close(_bbox_iou_cxcywh(target, target), torch.ones(1))
        disjoint = torch.tensor([[0.05, 0.05, 0.05, 0.05]])
        torch.testing.assert_close(_bbox_iou_cxcywh(disjoint, target), torch.zeros(1))


if __name__ == "__main__":
    unittest.main()
