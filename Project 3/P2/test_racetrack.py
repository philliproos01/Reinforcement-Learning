"""Combined simulator, learning-animation, and merged-workflow tests."""

import random
import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from visualization import LearningAnimation
from racetrack import ACTION_DELTAS, Track, episode, new_q, route_initialized_q, sarsa_episode


class RacetrackTests(unittest.TestCase):
    def test_digitized_tracks(self):
        left, right = Track("left"), Track("right")
        self.assertEqual((left.width, left.height, len(left.cells)), (17, 32, 298))
        self.assertEqual((right.width, right.height, len(right.cells)), (32, 30, 515))
        self.assertEqual((len(left.starts), len(left.finishes)), (6, 6))
        self.assertEqual((len(right.starts), len(right.finishes)), (23, 9))

    def test_velocity_limits_and_zero_at_start(self):
        track = Track("left")
        self.assertIn(ACTION_DELTAS.index((0, 0)), track.legal[0, 0, True])
        self.assertNotIn(ACTION_DELTAS.index((-1, 0)), track.legal[1, 0, False])
        self.assertNotIn(ACTION_DELTAS.index((1, 0)), track.legal[4, 0, False])

    def test_swept_path_hits_finish_and_outer_wall(self):
        track = Track("left")
        self.assertEqual(track.motion[13, 29, 4, 0].kind, "finish")
        self.assertEqual(track.motion[8, 10, 4, 4].kind, "crash")
        # The terminal crossing is detected before the projected endpoint.
        self.assertEqual((track.motion[13, 29, 4, 0].x,
                          track.motion[13, 29, 4, 0].y), (16, 29))
        right = Track("right")
        self.assertIn((1, 3), right.cells)
        # At this exact corner the diagonal destination is on track, but a
        # side cell is outside; the swept path must still crash.
        self.assertEqual(right.motion[0, 2, 1, 1].kind, "crash")

    def test_action_failure_and_crash_reset(self):
        track = Track("left")
        action = ACTION_DELTAS.index((1, 1))
        state = (3, 0, 0, 0)
        next_state, done, crashed = track.step(state, action, random.Random(1), 1.0)
        self.assertEqual(next_state, state)
        self.assertFalse(done or crashed)
        next_state, done, crashed = track.step((8, 0, 0, 0), action,
                                               random.Random(1), 0.0)
        self.assertIn(next_state[:2], track.starts)
        self.assertEqual(next_state[2:], (0, 0))
        self.assertTrue(crashed)
        self.assertFalse(done)

    def test_route_initialization_reaches_finish_from_every_start(self):
        for name in ("left", "right"):
            track = Track(name)
            q = route_initialized_q(track)
            for start in track.starts:
                _, steps, crashes, done, _ = episode(
                    track, q, random.Random(7), 0.0, 100,
                    failure_probability=0.0, start=start,
                )
                self.assertTrue(done, (name, start))
                self.assertEqual(crashes, 0, (name, start))
                self.assertLess(steps, 20)

class SarsaTests(unittest.TestCase):
    def test_updates_from_sampled_action_and_zeroes_terminal_continuation(self):
        reset, finish = (1, 0, 0, 0), (2, 0, 1, 0)
        track = Mock(starts=((0, 0),))
        track.step.side_effect = [(reset, False, True), (finish, True, False)]
        q = np.zeros((1, 3, 5, 5, 9), dtype=np.float32)
        q[0, 1, 0, 0, 3] = -4  # The sampled next action is not greedy.
        q[0, 2, 1, 0] = 100
        rng = random.Random(1)
        with patch("racetrack.epsilon_greedy", side_effect=[2, 3]) as choose:
            self.assertEqual(sarsa_episode(track, q, rng, 0.2, 1.0), 2)
        self.assertEqual(choose.call_count, 2)
        self.assertEqual(track.step.call_args_list, [
            call((0, 0, 0, 0), 2, rng, 0.1), call(reset, 3, rng, 0.1),
        ])
        self.assertEqual(q[0, 0, 0, 0, 2], -5)
        self.assertEqual(q[0, 1, 0, 0, 3], -1)

    def test_time_cap_keeps_the_bootstrap_update(self):
        track = Mock(starts=((0, 0),))
        track.step.return_value = ((1, 0, 1, 0), False, False)
        q = np.zeros((1, 2, 5, 5, 9), dtype=np.float32)
        q[0, 1, 1, 0, 3] = -5
        with patch("racetrack.epsilon_greedy", side_effect=[2, 3]):
            self.assertEqual(sarsa_episode(track, q, random.Random(1), 0.2, 0.5, max_steps=1), 1)
        self.assertEqual(q[0, 0, 0, 0, 2], -3)
        self.assertEqual(q[0, 1, 1, 0, 3], -5)


class LearningAnimationTests(unittest.TestCase):
    def test_recording_does_not_change_training(self):
        track = Track("left")
        reference = route_initialized_q(track)
        recorded = reference.copy()
        reference_rng, recorded_rng = random.Random(11), random.Random(11)
        global_rng_state = random.getstate()
        animation = LearningAnimation(track, 0.05, 11)
        before_capture = recorded.copy()
        animation.capture(recorded, 0, 15.0)
        np.testing.assert_array_equal(recorded, before_capture)
        for checkpoint in range(1, 4):
            for q, rng in ((reference, reference_rng), (recorded, recorded_rng)):
                for _ in range(20):
                    sarsa_episode(track, q, rng, 0.05, 0.02)
            animation.capture(recorded, checkpoint * 20, 15.0)
        np.testing.assert_array_equal(reference, recorded)
        self.assertEqual(reference_rng.getstate(), recorded_rng.getstate())
        self.assertEqual(random.getstate(), global_rng_state)
        self.assertTrue(all(s["positions"][0] == animation.start
                            for s in animation.checkpoints))

    def test_gif_preserves_checkpoints_without_creating_extra_files(self):
        track = Track("left")
        animation = LearningAnimation(track, 0.05, 11, max_steps=20)
        stationary = new_q(track)
        x, y = animation.start
        stationary[y, x, 0, 0, ACTION_DELTAS.index((0, 0))] = 1
        animation.capture(stationary, 0, 500.0)
        animation.capture(route_initialized_q(track), 1000, 15.0)
        self.assertFalse(animation.checkpoints[0]["finished"])
        self.assertTrue(animation.checkpoints[1]["finished"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "learning.gif"
            animation.save(path)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()),
                             ["learning.gif"])
            self.assertEqual([s["training_episodes"] for s in animation.checkpoints],
                             [0, 1000])
            with Image.open(path) as gif:
                self.assertEqual(gif.n_frames, sum(
                    len(s["positions"]) for s in animation.checkpoints))
                self.assertEqual(gif.info["loop"], 0)
                for frame_index in range(gif.n_frames):
                    gif.seek(frame_index)
                    gif.load()

    def test_crash_resets_are_identified_in_the_trace(self):
        animation = LearningAnimation(Track("left"), 0.05, 11, max_steps=5)
        animation.capture(new_q(animation.track), 0, 500.0)
        snapshot = animation.checkpoints[0]
        self.assertGreater(snapshot["crashes"], 0)
        self.assertEqual(len(snapshot["crash_steps"]), snapshot["crashes"])
        for step in snapshot["crash_steps"]:
            self.assertIn(snapshot["positions"][step], animation.track.starts)


class MergedWorkflowTests(unittest.TestCase):
    def test_model_distinguishes_slow_finish_from_possible_nontermination(self):
        from experiments import policy_steps

        # State 0 finishes with probability .9 on each step. State 1 is a trap.
        # A crash from state 2 can reset to either of those two starts.
        steps, _ = policy_steps(np.array([-1, 1, -2]), np.array([0, 1, -1]), np.array([0, 1]))
        self.assertAlmostEqual(steps[0], 1 / 0.9)
        self.assertTrue(np.isinf(steps[1:]).all())

    def test_policy_archive_keeps_other_phases(self):
        from experiments import load_policies, save_policies

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policies.npz"
            original = np.arange(12, dtype=np.float32)
            updated = original + 1
            save_policies(path, {"q_left": original})
            save_policies(path, {"q_left_refined": updated})
            save_policies(path, {"q_left": updated})
            policies = load_policies(path)
            self.assertEqual(set(policies), {"q_left", "q_left_refined"})
            np.testing.assert_array_equal(policies["q_left"], updated)
            np.testing.assert_array_equal(policies["q_left_refined"], updated)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_training_writes_gifs_measurements_policies_and_plots(self):
        from experiments import (configuration, load_policies, read_measurements,
                                 plot_results, save_measurements, train)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                for phase in ("main", "refined"):
                    config = replace(configuration(phase), episodes=10, checkpoint=5,
                                     evaluation_episodes=3, final_evaluation_episodes=4)
                    train(phase, output, config)
            expected = {"policies.npz", "measurements.csv", "learning_left.gif",
                        "learning_right.gif", "refined_learning_left.gif",
                        "refined_learning_right.gif"}
            self.assertEqual({p.name for p in output.iterdir()}, expected)
            rows = read_measurements(output / "measurements.csv")
            self.assertEqual(len(rows), 88)
            self.assertEqual({r["epsilon"] for r in rows if r["phase"] == "main"},
                             {0.05, 0.20})
            self.assertTrue(any(r["sample"] == "final" for r in rows))
            policies = load_policies(output / "policies.npz")
            self.assertEqual(set(policies), {"q_left", "q_right", "q_left_refined",
                                             "q_right_refined"})
            # Updating a phase replaces its measurements, preserving the other phase.
            main_rows = [r for r in rows if r["phase"] == "main"]
            save_measurements(output / "measurements.csv", "main", main_rows)
            self.assertEqual(len(read_measurements(output / "measurements.csv")), 88)
            plots = {"main_learning_curves.png", "refined_learning_curves.png",
                     "policy_trajectories.png"}
            plot_results(output, benchmarks={})
            self.assertEqual({p.name for p in output.iterdir()}, expected | plots)
            for name in plots:
                with Image.open(output / name) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()


if __name__ == "__main__":
    unittest.main()
