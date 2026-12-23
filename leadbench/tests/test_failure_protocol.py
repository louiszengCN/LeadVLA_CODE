import argparse
import unittest

from leadbench.runner.failure_protocol import (
    COMBINED_FAST_FAIL_V2,
    ENABLE_KEY,
    FOLLOWER_GOAL_ENABLE_KEY,
    FOLLOWER_GOAL_FAST_FAIL_V1,
    FOLLOWER_GOAL_HOLD_KEY,
    FOLLOWER_GOAL_SPEED_KEY,
    PROTOCOL_KEY,
    TARGET_OVERTAKE_FAST_FAIL_V1,
    add_fast_fail_arguments,
    cli_failure_rule_overrides,
    effective_failure_rules,
)


class FailureProtocolTest(unittest.TestCase):
    def test_paper_suite_keeps_collision_only_protocol(self):
        plan = {
            "evaluation_protocol_id": "leadbench_collision_v1",
            "terminate_on_behavior_failure": False,
        }
        self.assertEqual(effective_failure_rules(plan), plan)
        smoke = effective_failure_rules(plan, {ENABLE_KEY: True})
        self.assertEqual(smoke[PROTOCOL_KEY], COMBINED_FAST_FAIL_V2)

    def test_default_is_verified_thresholds_not_legacy_plan(self):
        old = {
            "terminate_on_behavior_failure": False,
            "target_overtake_margin_m": 1.0,
            "target_overtake_timeout_s": 2.0,
        }
        actual = effective_failure_rules(old)
        self.assertEqual(actual[PROTOCOL_KEY], COMBINED_FAST_FAIL_V2)
        self.assertTrue(actual[ENABLE_KEY])
        self.assertTrue(actual[FOLLOWER_GOAL_ENABLE_KEY])
        self.assertEqual(
            (actual[FOLLOWER_GOAL_HOLD_KEY], actual[FOLLOWER_GOAL_SPEED_KEY]), (0.5, 0.15)
        )
        self.assertFalse(actual["terminate_on_behavior_failure"])
        self.assertEqual(
            (actual["target_overtake_margin_m"], actual["target_overtake_timeout_s"]), (2.0, 5.0)
        )

    def test_legacy_optout_does_not_change_identity(self):
        old = {"terminate_on_behavior_failure": False, "evaluation_protocol_id": "frozen"}
        self.assertEqual(effective_failure_rules(old, {ENABLE_KEY: False}), old)

    def test_cli_can_replay_v1_without_changing_old_manifest_identity(self):
        parser = argparse.ArgumentParser()
        add_fast_fail_arguments(parser)
        args = parser.parse_args(["--no-fast-fail-follower-goal"])
        overrides = cli_failure_rule_overrides(
            args.fast_fail_target_overtake, args.fast_fail_follower_goal
        )
        v1 = effective_failure_rules({"terminate_on_behavior_failure": False}, overrides)
        self.assertEqual(
            v1,
            {
                "terminate_on_behavior_failure": False,
                ENABLE_KEY: True,
                PROTOCOL_KEY: TARGET_OVERTAKE_FAST_FAIL_V1,
                "target_overtake_margin_m": 2.0,
                "target_overtake_timeout_s": 5.0,
            },
        )

    def test_goal_only_has_an_unambiguous_protocol_id(self):
        rules = effective_failure_rules({}, {ENABLE_KEY: False, FOLLOWER_GOAL_ENABLE_KEY: True})
        self.assertEqual(rules[PROTOCOL_KEY], FOLLOWER_GOAL_FAST_FAIL_V1)
        self.assertNotIn(ENABLE_KEY, rules)
        self.assertTrue(rules[FOLLOWER_GOAL_ENABLE_KEY])

    def test_explicit_threshold_overrides_must_be_a_positive_finite_pair(self):
        m, t = "target_overtake_margin_m", "target_overtake_timeout_s"
        self.assertEqual(effective_failure_rules({}, {m: 3, t: 6})[m], 3.0)
        for overrides in ({m: 1}, {t: 1}, {m: 2, t: float("nan")}, {m: 0, t: 5}):
            with self.assertRaises(ValueError):
                effective_failure_rules({}, overrides)
