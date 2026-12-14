import random
import unittest
from bisect import bisect_right
from unittest.mock import patch

from diagnostics import MIN_VISITS, checkpoint_outcomes, displayed_actions
from experiment import summarize
from sarsa import (HEIGHT_EDGES, VELOCITY_EDGES, Trial, evaluate_trial, new_q,
                   record_replay, reward, state_index, train_episode)
from vertical_sim import CEILING, DT, Step, advance


class SimulatorTests(unittest.TestCase):
    def test_free_flight_integrates_position_and_velocity(self):
        self.assertEqual(advance(3.0, -1.0, 2), Step(2.8125, -0.5, DT, None))

    def test_touchdown_happens_between_updates(self):
        step = advance(0.1, -1.0, 1)
        self.assertEqual((step.height, step.velocity, step.outcome), (0.0, -1.0, "touchdown"))
        self.assertAlmostEqual(step.duration, 0.1)

    def test_braking_cannot_skip_ground_contact(self):
        # The trajectory ends above ground but first touches down at 0.05 s.
        step = advance(0.01, -0.25, 2)
        self.assertEqual(step.outcome, "touchdown")
        self.assertAlmostEqual(step.duration, 0.05)
        self.assertAlmostEqual(step.velocity, -0.15)

    def test_ceiling_contact_is_not_a_landing(self):
        step = advance(CEILING - 0.1, 1.0, 1)
        self.assertEqual((step.height, step.velocity, step.outcome), (CEILING, 1.0, "ceiling"))
        self.assertAlmostEqual(step.duration, 0.1)

    def test_weight_changes_only_touchdown_reward(self):
        for step in (advance(CEILING - 0.1, 1.0, 1), advance(3.0, -1.0, 2)):
            self.assertEqual(reward(step, 0.02), reward(step, 1))
        impact = advance(0.25, -2.0, 1)
        self.assertAlmostEqual(reward(impact, 0.02), -0.23)
        self.assertAlmostEqual(reward(impact, 1), -4.15)


class SarsaTests(unittest.TestCase):
    def test_replay_uses_the_greedy_evaluation_and_exact_touchdown(self):
        q = new_q()
        before = [values.copy() for values in q]
        replay = record_replay(q, (5.0, 0.0))
        self.assertEqual(q, before)
        self.assertEqual(replay.trial, evaluate_trial(q, (5.0, 0.0)))
        self.assertEqual(replay.samples[0], (0.0, 5.0, 0.0))
        self.assertEqual(replay.samples[-1], (replay.trial.seconds, 0.0, -replay.trial.speed))

    def test_uses_sampled_next_action_and_does_not_bootstrap_touchdown(self):
        q = new_q()
        current = state_index(2.0, -1.0)
        following = state_index(1.0, -1.0)
        q[following] = [100.0, -3.0, 0.0]
        visits = [0] * len(q)
        transitions = [Step(1.0, -1.0, DT, None), Step(0.0, -2.0, 0.05, "touchdown")]
        with patch("sarsa.behavior_action", side_effect=[0, 1]) as choose:
            with patch("sarsa.advance", side_effect=transitions) as move:
                train_episode(q, (2.0, -1.0), 1.0, 1.0, 0.1, random.Random(7), visits=visits)
        self.assertEqual([call.args[-1] for call in move.call_args_list], [0, 1])
        self.assertEqual(choose.call_count, 2)
        self.assertAlmostEqual(q[current][0], -3.15)
        self.assertAlmostEqual(q[following][1], -4.15)
        self.assertEqual((visits[current], visits[following], sum(visits)), (1, 1, 2))

    def test_time_cap_does_not_drop_last_bootstrap(self):
        q = new_q()
        q[state_index(1.0, -1.0)][2] = -2.0
        with patch("sarsa.MAX_STEPS", 1), patch("sarsa.behavior_action", side_effect=[0, 2]):
            with patch("sarsa.advance", return_value=Step(1.0, -1.0, DT, None)):
                train_episode(q, (2.0, -1.0), 1.0, 1.0, 0.1, random.Random(7))
        self.assertAlmostEqual(q[state_index(2.0, -1.0)][0], -2.15)

    def test_gentle_rate_counts_all_attempts(self):
        results = summarize([Trial("touchdown", 1, 0.9), Trial("touchdown", 3, 2), Trial("timeout", 20, None)])
        self.assertAlmostEqual(results["gentle_rate"], 1 / 3)
        self.assertAlmostEqual(results["touchdown_rate"], 2 / 3)
        self.assertEqual(results["mean_touchdown_time_s"], 2)


class DiagnosticTests(unittest.TestCase):
    def test_landing_outcomes_average_runs_and_split_hard_from_gentle(self):
        rows = [
            {"penalty": 1, "episodes": 500, "gentle_rate": 0.5, "touchdown_rate": 0.75,
             "ceiling_rate": 0.25, "timeout_rate": 0.0},
            {"penalty": 1, "episodes": 500, "gentle_rate": 0.0, "touchdown_rate": 0.25,
             "ceiling_rate": 0.25, "timeout_rate": 0.5},
        ]
        episodes, fractions = checkpoint_outcomes(rows, 1)
        self.assertEqual(episodes, [500])
        self.assertEqual(fractions[0].tolist(), [0.25, 0.25, 0.25, 0.25])

    def test_action_map_uses_the_same_bins_as_sarsa_and_masks_sparse_states(self):
        height, velocity = 0.94, -0.5
        q = new_q()
        visits = [0] * len(q)
        state = state_index(height, velocity)
        row = bisect_right(HEIGHT_EDGES, height) - 1
        column = bisect_right(VELOCITY_EDGES, velocity) - 1
        q[state][2] = 1
        visits[state] = MIN_VISITS - 1
        self.assertTrue(displayed_actions(q, visits).mask[row, column])
        visits[state] += 1
        self.assertEqual(displayed_actions(q, visits)[row, column], 2)


if __name__ == "__main__":
    unittest.main()
