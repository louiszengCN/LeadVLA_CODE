import unittest

import numpy as np

from train.data.lead_v3_dataset import coord_prompt, extrapolate_path_origin


class DatasetHelpersTest(unittest.TestCase):
    def test_coord_prompt_uses_two_decimals_and_axes(self):
        prompt = coord_prompt([[0.034, -0.056, 0.0], [1.005, 2.004, 0.0]])
        self.assertIn("x is forward and y is left", prompt)
        self.assertIn("(0.03,-0.06)", prompt)
        self.assertIn("(1.00,2.00)", prompt)

    def test_path_origin_linear_extrapolation(self):
        origin = extrapolate_path_origin(
            [[1.0, 2.0, 0.1], [2.0, 2.0, 0.2]],
            [1.0, 2.0],
        )
        np.testing.assert_allclose(origin, [0.0, 2.0, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
