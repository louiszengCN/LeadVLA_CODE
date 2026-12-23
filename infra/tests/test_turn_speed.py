import math
import unittest

from infra.trajectory.turn_speed import (
    LEGACY_TURN,
    NO_TURN_ATTENUATION,
    RELAXED_TURN,
    resolve_turn_speed_profile,
    turn_speed_scale,
)


class TurnSpeedTest(unittest.TestCase):
    def test_legacy_default_remains_the_same(self):
        self.assertEqual(resolve_turn_speed_profile({}), LEGACY_TURN)
        for d in range(-180, 181):
            self.assertAlmostEqual(turn_speed_scale(math.radians(d)), max(0.1, 1 - abs(d) / 45))

    def test_relaxed_mild_turn_and_backwards_safety(self):
        for degrees, speed in [(0, 1), (10, 1), (30, 27 / 35), (45, 0.6), (90, 0.1), (180, 0.1)]:
            self.assertAlmostEqual(turn_speed_scale(math.radians(degrees), RELAXED_TURN), speed)
            self.assertAlmostEqual(turn_speed_scale(math.radians(-degrees), RELAXED_TURN), speed)
        self.assertGreater(turn_speed_scale(math.radians(15), RELAXED_TURN), 0.9)

    def test_relaxed_is_continuous_monotone_bounded(self):
        seq = [turn_speed_scale(math.radians(i / 10), RELAXED_TURN) for i in range(1801)]
        self.assertTrue(all(0.1 <= y <= x <= 1 for x, y in zip(seq, seq[1:])))
        self.assertLess(max(x - y for x, y in zip(seq, seq[1:])), 0.002)

    def test_rejects_incorrect_configuration(self):
        self.assertEqual(
            resolve_turn_speed_profile({"lead_controller": {"turn_speed_profile": RELAXED_TURN}}),
            RELAXED_TURN,
        )
        with self.assertRaises(ValueError):
            resolve_turn_speed_profile({"lead_controller": {"turn_speed_profile": "typo"}})
        with self.assertRaises(ValueError):
            turn_speed_scale(math.nan, RELAXED_TURN)

    def test_no_attenuation_is_explicit_and_leaves_scale_at_one(self):
        config = {"lead_controller": {"turn_speed_profile": NO_TURN_ATTENUATION}}
        self.assertEqual(resolve_turn_speed_profile(config), NO_TURN_ATTENUATION)
        for degrees in (-180, -90, -40.5, 0, 30, 90, 180):
            self.assertEqual(turn_speed_scale(math.radians(degrees), NO_TURN_ATTENUATION), 1.0)


if __name__ == "__main__":
    unittest.main()
