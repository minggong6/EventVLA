import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eventvla.model.memory_retention import (  # noqa: E402
    build_action_signature,
    retain_keyframes,
    validate_retention_policy,
)


def _entry(step, confidence, signature=None):
    return {
        "step": step,
        "confidence": confidence,
        "action_signature": signature,
    }


class MemoryRetentionTest(unittest.TestCase):
    def test_fifo_matches_latest_keyframe_behavior(self):
        retained, trace = retain_keyframes(
            entries=[
                _entry(10, 0.95),
                _entry(20, 0.20),
                _entry(30, 0.80),
            ],
            capacity=2,
            policy="fifo",
        )

        self.assertEqual([entry["step"] for entry in retained], [20, 30])
        self.assertEqual(trace["evicted_steps"], [10])
        self.assertTrue(trace["newest_candidate_retained"])

    def test_confidence_topk_is_chronological_after_selection(self):
        retained, trace = retain_keyframes(
            entries=[
                _entry(10, 0.95),
                _entry(20, 0.20),
                _entry(30, 0.80),
            ],
            capacity=2,
            policy="confidence_topk",
        )

        self.assertEqual([entry["step"] for entry in retained], [10, 30])
        self.assertEqual(trace["evicted_steps"], [20])

    def test_action_diversity_keeps_distinct_action_phase(self):
        x_motion = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        nearly_same_x_motion = np.asarray([0.99, 0.01, 0.0], dtype=np.float32)
        y_motion = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

        retained, trace = retain_keyframes(
            entries=[
                _entry(10, 0.99, x_motion),
                _entry(20, 0.98, nearly_same_x_motion),
                _entry(30, 0.80, y_motion),
            ],
            capacity=2,
            policy="action_diversity",
            confidence_weight=0.20,
            diversity_weight=0.80,
        )

        self.assertEqual([entry["step"] for entry in retained], [10, 30])
        self.assertEqual(trace["evicted_steps"], [20])
        self.assertTrue(trace["newest_candidate_retained"])

    def test_action_diversity_falls_back_to_confidence_without_signatures(self):
        retained, _ = retain_keyframes(
            entries=[
                _entry(10, 0.90),
                _entry(20, 0.70),
                _entry(30, 0.10),
            ],
            capacity=2,
            policy="action_diversity",
        )

        self.assertEqual([entry["step"] for entry in retained], [10, 20])

    def test_action_signature_is_normalized_and_direction_sensitive(self):
        x_actions = np.asarray(
            [
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
        y_actions = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 0.5],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )

        x_signature = build_action_signature(x_actions)
        y_signature = build_action_signature(y_actions)

        self.assertIsNotNone(x_signature)
        self.assertIsNotNone(y_signature)
        self.assertAlmostEqual(float(np.linalg.norm(x_signature)), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(y_signature)), 1.0, places=6)
        self.assertLess(float(np.dot(x_signature, y_signature)), 0.25)

    def test_zero_capacity_disables_visible_memory(self):
        retained, trace = retain_keyframes(
            entries=[_entry(10, 0.90)],
            capacity=0,
            policy="fifo",
        )

        self.assertEqual(retained, [])
        self.assertEqual(trace["retained_steps"], [])
        self.assertEqual(trace["evicted_steps"], [10])

    def test_unknown_policy_fails_fast(self):
        with self.assertRaises(ValueError):
            validate_retention_policy("unknown")


if __name__ == "__main__":
    unittest.main()
