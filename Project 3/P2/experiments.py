"""Train, refine, analyze, and plot Sarsa racetrack experiments.

Run: python experiments.py [all|main|refine|analyze|plot] [--quick]
Plots are saved as PNGs. Add --show for interactive graph windows.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from racetrack import ACTION_DELTAS, Track, episode, greedy_action, route_initialized_q, sarsa_episode
from visualization import LearningAnimation, display_figures, main_learning_figure, refinement_figure, trajectory_figure


def build_model(track):
    states = sorted(
        (x, y, vx, vy)
        for x, y in track.cells - track.finishes
        for vx in range(5) for vy in range(5)
        if (vx, vy) != (0, 0) or (x, y) in track.start_set
    )
    lookup = {state: i for i, state in enumerate(states)}
    n = len(states)
    # -1 = finish (zero continuation); -2 = crash (uniform random start).
    intended = np.full((n, 9), -1, dtype=np.int32)
    failure = np.full(n, -1, dtype=np.int32)
    legal = np.zeros((n, 9), dtype=bool)

    def encode(x, y, vx, vy):
        motion = track.motion[x, y, vx, vy]
        if motion.kind == "finish":
            return -1
        if motion.kind == "crash":
            return -2
        return lookup[(motion.x, motion.y, vx, vy)]

    for i, (x, y, vx, vy) in enumerate(states):
        failure[i] = encode(x, y, vx, vy)
        for action in track.legal[vx, vy, (x, y) in track.start_set]:
            ax, ay = ACTION_DELTAS[action]
            intended[i, action] = encode(x, y, vx + ax, vy + ay)
            legal[i, action] = True
    start_indices = np.asarray([lookup[(x, y, 0, 0)] for x, y in track.starts])
    return states, intended, failure, legal, start_indices

def continuation(indices, values, restart_value):
    result = np.zeros(indices.shape, dtype=float)
    moving = indices >= 0
    result[moving] = values[indices[moving]]
    result[indices == -2] = restart_value
    return result


def policy_steps(intended, failure, starts):
    """Evaluate a fixed policy, assigning infinity where a race can stall forever."""
    state_count = len(failure)
    restart, finish = state_count, state_count + 1

    def node(outcome):
        if outcome == -1:
            return finish
        if outcome == -2:
            return restart
        return int(outcome)

    predecessors = [[] for _ in range(state_count + 2)]
    for state, (planned, failed) in enumerate(zip(intended, failure)):
        predecessors[node(planned)].append(state)
        predecessors[node(failed)].append(state)
    for start in starts:
        predecessors[start].append(restart)

    def ancestors(nodes):
        seen = set(nodes)
        pending = deque(seen)
        while pending:
            for previous in predecessors[pending.popleft()]:
                if previous not in seen:
                    seen.add(previous)
                    pending.append(previous)
        return seen

    # In a finite Markov chain, a reachable state with no path to the finish
    # gives a positive probability of never finishing.
    cannot_finish = set(range(state_count + 2)) - ancestors([finish])
    can_stall = ancestors(cannot_finish)
    proper = np.asarray([i for i in range(state_count) if i not in can_stall], dtype=int)
    values = np.full(state_count, np.inf)
    if not proper.size:
        return values, 0

    values[proper] = 0.0
    planned, failed = intended[proper], failure[proper]
    for iterations in range(1, 100_001):
        restart_value = float(values[starts].mean())
        updated = (1 + 0.9 * continuation(planned, values, restart_value)
                   + 0.1 * continuation(failed, values, restart_value))
        delta = float(np.max(np.abs(updated - values[proper])))
        values[proper] = updated
        if delta < 1e-10:
            return values, iterations
    values[proper] = np.nan
    return values, iterations


def solve(track, q_learned):
    states, intended, failure, legal, starts = build_model(track)
    values = np.zeros(len(states), dtype=float)
    iterations = 0
    for iterations in range(1, 10_001):
        restart = float(np.mean(values[starts]))
        q_values = (1 + 0.9 * continuation(intended, values, restart)
                    + 0.1 * continuation(failure, values, restart)[:, None])
        q_values[~legal] = np.inf
        updated = np.min(q_values, axis=1)
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        if delta < 1e-10:
            break
    else:
        raise RuntimeError("Optimal value iteration did not converge")
    optimal_steps = float(np.mean(values[starts]))
    optimal_actions = np.argmin(q_values, axis=1)

    # Evaluate the fixed greedy Sarsa policy in the same model.
    chosen = np.asarray([greedy_action(q_learned, state) for state in states])
    learned_values, policy_iterations = policy_steps(
        intended[np.arange(len(states)), chosen], failure, starts,
    )
    learned_start_values = learned_values[starts]
    learned_steps = np.inf if np.isinf(learned_start_values).any() else float(learned_start_values.mean())

    baseline = route_initialized_q(track)
    baseline_chosen = np.asarray([greedy_action(baseline, state) for state in states])
    baseline_values, _ = policy_steps(
        intended[np.arange(len(states)), baseline_chosen], failure, starts,
    )

    return {
        "states": len(states),
        "optimal_expected_steps": optimal_steps,
        "route_initializer_expected_steps": float(np.mean(baseline_values[starts])),
        "trained_td_expected_steps": learned_steps,
        "trained_excess_steps": learned_steps - optimal_steps,
        "trained_vs_initializer_steps": learned_steps - float(np.mean(baseline_values[starts])),
        "optimal_value_iterations": iterations,
        "trained_policy_iterations": policy_iterations,
        "optimal_start_actions": [ACTION_DELTAS[optimal_actions[i]] for i in starts],
        "trained_start_actions": [ACTION_DELTAS[chosen[i]] for i in starts],
        "optimal_start_expected_steps": [float(values[i]) for i in starts],
        "trained_start_expected_steps": [float(learned_values[i]) for i in starts],
    }


ROOT = Path(__file__).resolve().parent
FIELDS = (
    "phase", "sample", "track", "epsilon", "seed", "episodes",
    "training_mean_steps", "greedy_mean_steps", "greedy_success_rate",
    "greedy_mean_crashes", "evaluation_episodes",
)


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int
    checkpoint: int
    alpha: float
    epsilons: tuple[float, ...]
    seeds: tuple[int, ...]
    evaluation_episodes: int
    final_evaluation_episodes: int
    max_steps: int = 500


def configuration(phase, quick=False):
    if phase == "main":
        return TrainingConfig(
            200 if quick else 20_000, 50 if quick else 1_000,
            0.02, (0.05, 0.20), (11, 23, 37, 53, 71),
            20 if quick else 200, 50 if quick else 1_000,
        )
    if phase == "refined":
        return TrainingConfig(
            2_000 if quick else 300_000, 500 if quick else 10_000,
            0.005, (0.02,), (11,), 50 if quick else 500,
            100 if quick else 1_000,
        )
    raise ValueError(f"Unknown training phase: {phase}")


def evaluate(track, q, rng_seed, count, max_steps=500):
    rng = random.Random(rng_seed)
    lengths, crashes, successes = [], [], []
    for _ in range(count):
        _, steps, n_crashes, done, _ = episode(
            track, q, rng, 0.0, max_steps, failure_probability=0.1,
        )
        lengths.append(steps)
        crashes.append(n_crashes)
        successes.append(done)
    return {
        "greedy_mean_steps": float(np.mean(lengths)),
        "greedy_mean_crashes": float(np.mean(crashes)),
        "greedy_success_rate": float(np.mean(successes)),
    }


def load_policies(path):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def save_policies(path, updates):
    """Replace updated policies while preserving other training phases."""
    policies = load_policies(path)
    policies.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **policies)


def read_measurements(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("seed", "episodes", "evaluation_episodes"):
            row[key] = int(row[key])
        for key in ("epsilon", "training_mean_steps", "greedy_mean_steps",
                    "greedy_success_rate", "greedy_mean_crashes"):
            if row[key] != "":
                row[key] = float(row[key])
    return rows


def save_measurements(path, phase, updates):
    """Rerunning a phase replaces its rows instead of duplicating them."""
    rows = [r for r in read_measurements(path) if r["phase"] != phase]
    rows.extend(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def train(phase, output, config):
    if config.episodes <= 0 or config.checkpoint <= 0:
        raise ValueError("Episode and checkpoint counts must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, policies = [], {}
    for name in ("left", "right"):
        track = Track(name)
        for epsilon in config.epsilons:
            for seed in config.seeds:
                q = route_initialized_q(track)
                rng = random.Random(seed)
                animation = LearningAnimation(track, epsilon, seed) if (
                    epsilon == config.epsilons[0] and seed == config.seeds[0]
                ) else None
                evaluation_seed = 100_000 + seed if phase == "main" else 500_000
                final_seed = 700_000 + seed if phase == "main" else 900_000

                def record(episodes, result, sample="checkpoint", training_mean=""):
                    rows.append({
                        "phase": phase, "sample": sample, "track": name,
                        "epsilon": epsilon, "seed": seed, "episodes": episodes,
                        "training_mean_steps": training_mean, **result,
                        "evaluation_episodes": config.final_evaluation_episodes
                        if sample == "final" else config.evaluation_episodes,
                    })

                initial = evaluate(track, q, evaluation_seed,
                                   config.evaluation_episodes, config.max_steps)
                record(0, initial)
                if animation is not None:
                    animation.capture(q, 0, initial["greedy_mean_steps"])
                completed = 0
                while completed < config.episodes:
                    batch = min(config.checkpoint, config.episodes - completed)
                    lengths = [
                        sarsa_episode(track, q, rng, epsilon, config.alpha, config.max_steps)
                        for _ in range(batch)
                    ]
                    completed += batch
                    result = evaluate(track, q, evaluation_seed + completed,
                                      config.evaluation_episodes, config.max_steps)
                    record(completed, result, training_mean=float(np.mean(lengths)))
                    if animation is not None:
                        animation.capture(q, completed, result["greedy_mean_steps"])
                    if phase == "refined" and (completed % 50_000 == 0
                                               or completed == config.episodes):
                        print(f"{name} refined {completed:,} episodes: "
                              f"mean = {result['greedy_mean_steps']:.3f}", flush=True)
                final = evaluate(track, q, final_seed,
                                 config.final_evaluation_episodes, config.max_steps)
                record(completed, final, sample="final")
                if animation is not None:
                    suffix = "_refined" if phase == "refined" else ""
                    policies[f"q_{name}{suffix}"] = q
                    prefix = "refined_" if phase == "refined" else ""
                    animation.save(output / f"{prefix}learning_{name}.gif")
                print(f"{name} {phase} epsilon={epsilon:.2f} seed={seed}: "
                      f"mean = {final['greedy_mean_steps']:.3f}, "
                      f"success = {final['greedy_success_rate']:.3f}", flush=True)
    save_policies(output / "policies.npz", policies)
    save_measurements(output / "measurements.csv", phase, rows)
    return rows, policies


def analyze(output):
    policies = load_policies(Path(output) / "policies.npz")
    if not policies:
        raise FileNotFoundError("No policies.npz found. Run main, refine, or all first.")
    results = {}
    for name in ("left", "right"):
        track = Track(name)
        for suffix, label in (("", "main"), ("_refined", "refined")):
            key = f"q_{name}{suffix}"
            if key not in policies:
                continue
            result = results[key] = solve(track, policies[key])
            learned = result["trained_td_expected_steps"]
            optimum = result["optimal_expected_steps"]
            if np.isfinite(learned):
                detail = f"expected steps = {learned:.3f}, gap = {learned - optimum:.3f}"
            elif np.isinf(learned):
                detail = "expected steps = infinite (policy can stall)"
            else:
                detail = "uncapped policy evaluation did not converge"
            print(f"{name} {label}: {detail}, optimum = {optimum:.3f}", flush=True)
    return results


def plot_results(output, seconds=None, benchmarks=None, phases=("main", "refined"), *, show=False):
    from matplotlib import pyplot as plt

    output = Path(output)
    rows = [r for r in read_measurements(output / "measurements.csv")
            if r["phase"] in phases]
    policies = {key: value for key, value in load_policies(output / "policies.npz").items()
                if ("refined" if key.endswith("_refined") else "main") in phases}
    if not rows and not policies:
        raise FileNotFoundError("No saved results found. Run main, refine, or all first.")
    figures = []
    main_rows = [r for r in rows if r["phase"] == "main" and r["sample"] == "checkpoint"]
    if main_rows:
        figures.append(("main_learning_curves.png", main_learning_figure(main_rows)))
    refined_rows = [r for r in rows if r["phase"] == "refined"
                    and r["sample"] == "checkpoint"]
    if refined_rows:
        benchmarks = benchmarks if benchmarks is not None else analyze(output)
        optimum = {name: benchmarks[f"q_{name}_refined"]["optimal_expected_steps"]
                   for name in ("left", "right") if f"q_{name}_refined" in benchmarks}
        figures.append(("refined_learning_curves.png", refinement_figure(refined_rows, optimum)))
    if policies:
        figures.append(("policy_trajectories.png", trajectory_figure(policies)))
    try:
        for filename, figure in figures:
            figure.savefig(output / filename, dpi=150)
        if show:
            print("Opening graph windows. Close all windows to finish.", flush=True)
            display_figures([figure for _, figure in figures], seconds)
    finally:
        for _, figure in figures:
            plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="all",
                        choices=("all", "main", "refine", "analyze", "plot"))
    parser.add_argument("--quick", action="store_true",
                        help="Use a short smoke-test schedule and default to results_quick")
    parser.add_argument("--output", type=Path, help="Output directory (default: results)")
    parser.add_argument("--show", action="store_true", help="Open interactive graph windows")
    parser.add_argument("--display-seconds", type=float,
                        help="Close graph windows after this many seconds; default waits for you")
    args = parser.parse_args(argv)
    if args.display_seconds is not None and args.display_seconds <= 0:
        parser.error("--display-seconds must be positive")
    show = args.show or args.display_seconds is not None
    if not show:
        matplotlib.use("Agg")
    output = args.output or ROOT / ("results_quick" if args.quick else "results")
    if args.mode in ("all", "main"):
        train("main", output, configuration("main", args.quick))
    if args.mode in ("all", "refine"):
        train("refined", output, configuration("refined", args.quick))
    benchmarks = analyze(output) if args.mode in ("all", "analyze") else None
    if args.mode != "analyze":
        phases = ("main",) if args.mode == "main" else ("refined",) if args.mode == "refine" else ("main", "refined")
        plot_results(output, args.display_seconds, benchmarks, phases, show=show)
    print("Results:", output.resolve(), flush=True)


if __name__ == "__main__":
    main()
