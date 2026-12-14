"""Compare two touchdown speed penalties for Sarsa in a vertical drone landing."""

import argparse
import csv
import math
import random
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from diagnostics import PolicySnapshot, plot_action_map, plot_landing_outcomes
from sarsa import GENTLE_SPEED, Trial, evaluate_trial, new_q, record_replay, train_episode


ROOT = Path(__file__).resolve().parent
COLORS = ("#12698F", "#C15119")
LINE_STYLES = ("--", "-")
REPLAY_START = (5.0, 0.0)


def starts_for(seed: int, count: int) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    return [(rng.uniform(4.0, 6.0), rng.uniform(-0.5, 0.5)) for _ in range(count)]


def summarize(trials: list[Trial]) -> dict[str, float]:
    landed = [trial for trial in trials if trial.speed is not None]
    return {
        "touchdown_rate": len(landed) / len(trials),
        "gentle_rate": sum(trial.speed <= GENTLE_SPEED for trial in landed) / len(trials),
        "mean_touchdown_speed_m_s": mean(trial.speed for trial in landed) if landed else math.nan,
        "mean_touchdown_time_s": mean(trial.seconds for trial in landed) if landed else math.nan,
        "ceiling_rate": sum(trial.outcome == "ceiling" for trial in trials) / len(trials),
        "timeout_rate": sum(trial.outcome == "timeout" for trial in trials) / len(trials),
    }


def experiment(args, weights: tuple[float, float]):
    checkpoint_count, final_count = (30, 80) if args.quick else (96, 240)
    checkpoint_starts = starts_for(args.seed + 1_000_000, checkpoint_count)
    final_starts = starts_for(args.seed + 2_000_000, final_count)
    interval = max(1, args.episodes // 10)
    checkpoints = sorted({*range(0, args.episodes, interval), args.episodes})
    checkpoint_rows, final_rows, trial_rows = [], [], []
    replays, final_policies = {}, {}
    replay_checkpoints = set()
    if args.animate:
        replay_checkpoints = {checkpoints[round(i * (len(checkpoints) - 1) / 5)] for i in range(6)}

    for seed in range(args.seed, args.seed + args.runs):
        training_starts = starts_for(seed, args.episodes)
        for weight in weights:
            q = new_q()
            visits = [0] * len(q) if seed == args.seed else None
            exploration_rng = random.Random(seed + 3_000_000)
            completed = 0
            for checkpoint in checkpoints:
                for episode in range(completed, checkpoint):
                    progress = min(1.0, episode / (0.8 * args.episodes))
                    alpha = 0.20 - 0.13 * progress
                    epsilon = 0.30 - 0.275 * progress
                    train_episode(q, training_starts[episode], weight, alpha, epsilon, exploration_rng,
                                  visits=visits)
                trial_metrics = summarize([evaluate_trial(q, start) for start in checkpoint_starts])
                checkpoint_rows.append({"seed": seed, "penalty": weight, "episodes": checkpoint, **trial_metrics})
                if seed == args.seed and checkpoint in replay_checkpoints:
                    replays.setdefault(checkpoint, {})[weight] = record_replay(q, REPLAY_START)
                completed = checkpoint

            if visits is not None:
                replay = replays.get(completed, {}).get(weight)
                if replay is None:
                    replay = record_replay(q, REPLAY_START)
                final_policies[weight] = PolicySnapshot(q, visits, replay)
            trials = [evaluate_trial(q, start) for start in final_starts]
            final_rows.append({"seed": seed, "penalty": weight, **summarize(trials)})
            for scenario, ((height, velocity), trial) in enumerate(zip(final_starts, trials), start=1):
                trial_rows.append({
                    "seed": seed, "penalty": weight, "scenario": scenario,
                    "start_height_m": height, "start_velocity_m_s": velocity,
                    "outcome": trial.outcome, "duration_s": trial.seconds,
                    "touchdown_speed_m_s": trial.speed,
                })
        print(f"Finished paired training runs for seed {seed} ({seed - args.seed + 1}/{args.runs})", flush=True)

    return checkpoint_rows, final_rows, trial_rows, replays, final_policies


def write_csv(path: Path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path: Path, checkpoints, final_trials, weights, runs: int) -> None:
    fig, (learning, distribution) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.75, bottom=0.21, wspace=0.33)
    fig.text(0.085, 0.94, "Drone landing with Sarsa", fontsize=20, weight="bold")
    fig.text(0.085, 0.865, f"Vertical simulator  |  {runs} paired training seeds",
             fontsize=11, color="#455468")
    episodes = sorted({row["episodes"] for row in checkpoints})
    all_speeds = [row["touchdown_speed_m_s"] for row in final_trials if row["touchdown_speed_m_s"] is not None]
    speed_limit = max(2, math.ceil(max(all_speeds, default=0)))

    for weight, color, style in zip(weights, COLORS, LINE_STYLES):
        condition = [row for row in checkpoints if row["penalty"] == weight]
        rates = 100 * np.asarray([[row["gentle_rate"] for row in condition if row["episodes"] == episode]
                                  for episode in episodes])
        label = f"Speed penalty {weight:g}"
        rates_mean = rates.mean(axis=1)
        learning.plot(episodes, rates_mean, color=color, linestyle=style, linewidth=2, label=label)
        if runs > 1:
            half_width = 1.96 * rates.std(axis=1, ddof=1) / math.sqrt(runs)
            learning.fill_between(episodes, np.maximum(0, rates_mean - half_width),
                                  np.minimum(100, rates_mean + half_width), color=color, alpha=0.14)

        trials = [row for row in final_trials if row["penalty"] == weight]
        speeds = sorted(row["touchdown_speed_m_s"] for row in trials if row["touchdown_speed_m_s"] is not None)
        percentages = 100 * np.arange(len(speeds) + 1) / len(trials)
        distribution.step([0, *speeds, speed_limit], [*percentages, percentages[-1]],
                          where="post", color=color, linestyle=style, linewidth=2)

    learning.set(title="Gentle landing rate during training", xlabel="Training episodes",
                 ylabel="Gentle landings (%)", xlim=(0, episodes[-1]))
    learning.legend(frameon=False, loc="lower right")
    distribution.set(title="Final touchdown speeds", xlabel="Downward speed (m/s)",
                     ylabel="Attempts at or below speed (%)", xlim=(0, speed_limit))
    distribution.axvline(GENTLE_SPEED, color="#5E6571", linewidth=1, alpha=0.8)
    for axis in (learning, distribution):
        axis.set_ylim(-2, 103)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E5E8EE")
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(0.085, 0.065,
             f"Gray line marks the gentle threshold ({GENTLE_SPEED:g} m/s). Nonlandings count in both plots."
             + (" Shading shows approximate 95% intervals across training seeds." if runs > 1 else ""),
             fontsize=9, color="#455468")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_results(rows, weights) -> None:
    print("\nHeld-out greedy evaluation after training")
    print("Penalty    Landed     Gentle   Speed (m/s)*   Time (s)*   Ceiling   Timeout")
    for weight in weights:
        group = [row for row in rows if row["penalty"] == weight]
        result = {metric: np.nanmean([row[metric] for row in group])
                  for metric in ("touchdown_rate", "gentle_rate", "mean_touchdown_speed_m_s",
                                 "mean_touchdown_time_s", "ceiling_rate", "timeout_rate")
                  if any(math.isfinite(row[metric]) for row in group)}
        print(f"{weight:7g} {result['touchdown_rate']:9.1%} {result['gentle_rate']:10.1%}"
              f" {result.get('mean_touchdown_speed_m_s', math.nan):13.2f}"
              f" {result.get('mean_touchdown_time_s', math.nan):11.2f}"
              f" {result['ceiling_rate']:9.1%} {result['timeout_rate']:9.1%}")
    print("* Speed and time are averaged over touchdowns within each trained seed.")

    small = [row["gentle_rate"] for row in rows if row["penalty"] == weights[0]]
    large = [row["gentle_rate"] for row in rows if row["penalty"] == weights[1]]
    gains = 100 * (np.asarray(large) - np.asarray(small))
    if len(gains) > 1:
        rng = np.random.default_rng(809)
        sampled_gains = rng.choice(gains, size=(10_000, len(gains)), replace=True).mean(axis=1)
        low, high = np.quantile(sampled_gains, (0.025, 0.975))
        print(f"Increase in gentle landing rate: {gains.mean():.1f} percentage points"
              f" (95% paired seed bootstrap interval {low:.1f} to {high:.1f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use smaller training and evaluation budgets")
    parser.add_argument("--animate", action="store_true", help="save a GIF of landings at training checkpoints (Pillow)")
    parser.add_argument("--episodes", type=int, help="training episodes per seed and penalty")
    parser.add_argument("--runs", type=int, help="paired training seeds")
    parser.add_argument("--seed", type=int, default=42, help="first training seed (default: 42)")
    parser.add_argument("--small-penalty", type=float, default=0.02)
    parser.add_argument("--large-penalty", type=float, default=1.0)
    parser.add_argument("--output", type=Path, help="output directory (default: results or results_quick)")
    args = parser.parse_args()
    args.episodes = args.episodes if args.episodes is not None else (500 if args.quick else 10_000)
    args.runs = args.runs if args.runs is not None else (3 if args.quick else 20)
    weights = (args.small_penalty, args.large_penalty)
    if args.episodes < 1 or args.runs < 1:
        parser.error("episodes and runs must be positive")
    if not 0 <= weights[0] < weights[1] or not math.isfinite(weights[1]):
        parser.error("penalties must be finite and satisfy 0 <= small penalty < large penalty")

    output = args.output or ROOT / ("results_quick" if args.quick else "results")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints, final, trials, replays, final_policies = experiment(args, weights)
    write_csv(output / "checkpoint_metrics.csv", checkpoints)
    write_csv(output / "final_metrics.csv", final)
    write_csv(output / "landing_trials.csv", trials)
    plot_results(output / "landing_comparison.png", checkpoints, trials, weights, args.runs)
    plot_landing_outcomes(output / "landing_outcomes.png", checkpoints, weights, args.runs)
    plot_action_map(output / "learned_actions.png", final_policies, weights, args.seed, args.episodes,
                    REPLAY_START[0])
    if args.animate:
        from landing_animation import save_animation

        save_animation(output, replays, checkpoints, weights, REPLAY_START, args.seed)
    print_results(final, weights)
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
