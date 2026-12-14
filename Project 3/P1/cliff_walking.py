"""Compare one-step Sarsa and Q-learning on Sutton and Barto's Cliff Walking."""

import argparse
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


State = tuple[int, int]
Algorithm = Literal["Sarsa", "Q-learning"]
ActionValues = dict[State, list[float]]
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # Up, down, left, right
ALGORITHMS: tuple[Algorithm, ...] = ("Sarsa", "Q-learning")
STYLES = {"Sarsa": ("#0072B2", "-"), "Q-learning": ("#C34A00", "--")}


class EpisodeCosts(NamedTuple):
    step_cost: float
    cliff_cost: float
    mean_falls: float

    @property
    def total(self) -> float:
        return self.step_cost + self.cliff_cost


class GreedyReplay(NamedTuple):
    segments: list[list[State]]
    falls: list[State]
    steps: int
    reached_goal: bool


@dataclass(frozen=True)
class CliffWalking:
    rows: int = 4
    columns: int = 12
    step_reward: float = -1.0
    cliff_reward: float = -100.0
    start: State = field(init=False)
    goal: State = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "start", (self.rows - 1, 0))
        object.__setattr__(self, "goal", (self.rows - 1, self.columns - 1))

    def step(self, state: State, action: int) -> tuple[State, float, bool]:
        """Return the next state, reward, and whether the agent fell."""
        row, column = state
        row_change, column_change = MOVES[action]
        next_row = min(max(row + row_change, 0), self.rows - 1)
        next_column = min(max(column + column_change, 0), self.columns - 1)
        if next_row == self.rows - 1 and 0 < next_column < self.columns - 1:
            return self.start, self.cliff_reward, True
        return (next_row, next_column), self.step_reward, False


def epsilon_greedy(values: list[float], epsilon: float, rng: random.Random) -> int:
    """Explore uniformly and break greedy ties uniformly."""
    if rng.random() < epsilon:
        return rng.randrange(len(MOVES))
    best = max(values)
    return rng.choice([action for action, value in enumerate(values) if value == best])


def train(
    env: CliffWalking,
    algorithm: Algorithm,
    episodes: int,
    alpha: float,
    epsilon: float,
    rng: random.Random,
    *,
    final_q: ActionValues | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Record online returns and falls, optionally returning the final values via final_q."""
    q = {(r, c): [0.0] * len(MOVES) for r in range(env.rows) for c in range(env.columns)}
    returns = np.zeros(episodes)
    falls = np.zeros(episodes, dtype=int)

    for episode in range(episodes):
        state = env.start
        action = epsilon_greedy(q[state], epsilon, rng)
        episode_return = 0.0
        episode_falls = 0

        while True:
            next_state, reward, fell = env.step(state, action)
            episode_return += reward
            episode_falls += fell
            terminal = next_state == env.goal
            next_action = None
            target = reward

            # The task is undiscounted (gamma = 1). The goal has no future reward.
            if not terminal:
                if algorithm == "Sarsa":
                    next_action = epsilon_greedy(q[next_state], epsilon, rng)
                    target += q[next_state][next_action]
                else:
                    target += max(q[next_state])

            q[state][action] += alpha * (target - q[state][action])
            if terminal:
                break

            state = next_state
            # Sarsa executes the action it used in the update. Q-learning samples here.
            action = next_action if next_action is not None else epsilon_greedy(q[state], epsilon, rng)

        returns[episode] = episode_return
        falls[episode] = episode_falls

    if final_q is not None:
        final_q.update(q)
    return returns, falls


def experiment(
    env: CliffWalking, args: argparse.Namespace,
) -> dict[Algorithm, tuple[np.ndarray, np.ndarray]]:
    seed_source = random.Random(args.seed)
    results = {}
    for algorithm in ALGORITHMS:
        returns = np.empty((args.runs, args.episodes))
        falls = np.empty((args.runs, args.episodes), dtype=int)
        for run in range(args.runs):
            rng = random.Random(seed_source.getrandbits(64))
            returns[run], falls[run] = train(
                env, algorithm, args.episodes, args.alpha, args.epsilon, rng,
            )
        results[algorithm] = returns, falls
    return results


def episode_costs(
    results: dict[Algorithm, tuple[np.ndarray, np.ndarray]], env: CliffWalking, tail: int,
) -> dict[Algorithm, EpisodeCosts]:
    costs = {}
    for algorithm, (returns, falls) in results.items():
        mean_falls = float(falls[:, -tail:].mean())
        # A fall replaces one ordinary step reward with the larger cliff reward.
        cliff_cost = mean_falls * (env.step_reward - env.cliff_reward)
        step_cost = -float(returns[:, -tail:].mean()) - cliff_cost
        costs[algorithm] = EpisodeCosts(step_cost, cliff_cost, mean_falls)
    return costs


def greedy_replay(env: CliffWalking, q: ActionValues) -> GreedyReplay:
    """Follow the frozen greedy policy until it reaches the goal or repeats a state."""
    state = env.start
    seen = set()
    segments = [[state]]
    falls = []
    steps = 0
    while state != env.goal and state not in seen:
        seen.add(state)
        # Deterministic tie order matches MOVES: up, down, left, right.
        action = max(range(len(MOVES)), key=q[state].__getitem__)
        next_state, _, fell = env.step(state, action)
        if fell:
            dr, dc = MOVES[action]
            cliff_cell = (state[0] + dr, state[1] + dc)
            falls.append(cliff_cell)
            segments[-1].append(cliff_cell)
            segments.append([next_state])  # A reset is not a walked segment.
        else:
            segments[-1].append(next_state)
        state = next_state
        steps += 1
    return GreedyReplay(segments, falls, steps, state == env.goal)


def plot_learning_curves(
    results: dict[Algorithm, tuple[np.ndarray, np.ndarray]],
    env: CliffWalking,
    args: argparse.Namespace,
) -> None:
    window = min(10, args.episodes)
    episode_numbers = np.arange(window, args.episodes + 1)
    figure, axes = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True, height_ratios=[1.25, 1])
    figure.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.11, hspace=0.34)
    figure.text(0.12, 0.956, "Cliff Walking: Sarsa vs. Q-learning", fontsize=19, fontweight="bold")
    figure.text(
        0.12, 0.908,
        f"{env.rows} × {env.columns} grid  |  {args.runs} runs per method"
        f"  |  ε = {args.epsilon:g}  |  α = {args.alpha:g}"
        f"  |  step reward {env.step_reward:g}  |  cliff reward {env.cliff_reward:g}",
        fontsize=10, color="#465366",
    )
    for axis, title, ylabel, metric in zip(
        axes, ("Return during training", "Falls during training"),
        ("Reward per episode", "Cliff falls per episode"), (0, 1),
    ):
        for algorithm, data in results.items():
            # Smooth each run first, then estimate uncertainty across independent runs.
            cumulative = np.cumsum(np.pad(data[metric], ((0, 0), (1, 0))), axis=1)
            smoothed = (cumulative[:, window:] - cumulative[:, :-window]) / window
            average = smoothed.mean(axis=0)
            color, style = STYLES[algorithm]
            if args.runs > 1:
                half_width = 1.96 * smoothed.std(axis=0, ddof=1) / math.sqrt(args.runs)
                lower = average - half_width
                if metric == 1:
                    lower = np.maximum(0, lower)
                axis.fill_between(
                    episode_numbers, lower, average + half_width,
                    color=color, alpha=0.15, linewidth=0,
                )
            axis.plot(
                episode_numbers, average, style, color=color, label=algorithm,
                linewidth=2, marker="." if len(episode_numbers) == 1 else None,
            )
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        axis.set_ylabel(ylabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E2E7ED")
        axis.set_axisbelow(True)

    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set_xlabel("Training episode")
    axes[1].set_ylim(bottom=0)
    note = f"Trailing average over {window} episodes."
    if args.runs > 1:
        note += " Shading shows approximate 95% confidence intervals across runs."
    figure.text(0.12, 0.028, note, fontsize=9, color="#465366")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.plot, dpi=160)
    plt.close(figure)


def plot_return_breakdown(path: Path, costs: dict[Algorithm, EpisodeCosts],
                          env: CliffWalking, args: argparse.Namespace, tail: int) -> None:
    figure, axis = plt.subplots(figsize=(8.7, 3.9))
    figure.subplots_adjust(left=0.18, right=0.93, top=0.72, bottom=0.27)
    figure.text(0.18, 0.93, "Where the episode reward went", fontsize=20, weight="bold")
    figure.text(0.18, 0.83, f"Last {tail} training episodes per run  |  {args.runs} runs per method"
                f"  |  Cliff reward {env.cliff_reward:g}", fontsize=10, color="#465366")
    step_costs = [costs[algorithm].step_cost for algorithm in ALGORITHMS]
    cliff_costs = [costs[algorithm].cliff_cost for algorithm in ALGORITHMS]
    axis.barh(ALGORITHMS, step_costs, height=0.47, color="#2B6684", label="Step cost")
    axis.barh(ALGORITHMS, cliff_costs, left=step_costs, height=0.47,
              color="#D78B48", label="Extra cost from falls")
    largest = max(cost.total for cost in costs.values())
    for y, algorithm in enumerate(ALGORITHMS):
        cost = costs[algorithm]
        if cost.step_cost > 0.07 * largest:
            axis.text(cost.step_cost / 2, y, f"{cost.step_cost:.2f}", ha="center", va="center", color="white")
        if cost.cliff_cost > 0.07 * largest:
            axis.text(cost.step_cost + cost.cliff_cost / 2, y, f"{cost.cliff_cost:.2f}",
                      ha="center", va="center", color="#261809")
        axis.text(cost.total + largest * 0.02, y, f"{cost.total:.2f}", va="center", fontweight="bold")
    axis.set(xlim=(0, 1.15 * largest), xlabel="Mean cost per episode (negative return)")
    axis.invert_yaxis()
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color="#E2E7ED")
    axis.set_axisbelow(True)
    figure.legend(*axis.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.55, 0.045))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_greedy_paths(path: Path, env: CliffWalking, args: argparse.Namespace) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    figure.subplots_adjust(left=0.055, right=0.96, top=0.74, bottom=0.19, wspace=0.12)
    figure.text(0.055, 0.94, "Paths after training", fontsize=20, weight="bold")
    figure.text(0.055, 0.86, f"{args.episodes:,} training episodes  |  Shared training seed {args.seed}"
                f"  |  Greedy replay (ε = 0)  |  Cliff reward {env.cliff_reward:g}", fontsize=10, color="#465366")
    terrain = np.zeros((env.rows, env.columns), dtype=int)
    terrain[-1, 1:-1] = 1
    terrain[env.start], terrain[env.goal] = 2, 3
    terrain_colors = ("#F3F6FA", "#EAC9C1", "#C6E2F2", "#C7E7D3")
    palette = ListedColormap(terrain_colors)

    for axis, algorithm in zip(axes, ALGORITHMS):
        q = {}
        train(env, algorithm, args.episodes, args.alpha, args.epsilon, random.Random(args.seed), final_q=q)
        replay = greedy_replay(env, q)
        color, style = STYLES[algorithm]
        axis.imshow(terrain, cmap=palette, vmin=0, vmax=3, interpolation="nearest")
        axis.set_xticks(np.arange(-0.5, env.columns, 1))
        axis.set_yticks(np.arange(-0.5, env.rows, 1))
        axis.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
        axis.grid(color="white", linewidth=1.2)
        for segment in replay.segments:
            row, column = zip(*segment)
            axis.plot(column, row, style, color=color, linewidth=2.5, marker="o", markersize=4)
        for row, column in replay.falls:
            axis.plot(column, row, marker="x", color="#8A2525", markersize=11, markeredgewidth=2)
        for label, (row, column) in (("S", env.start), ("G", env.goal)):
            axis.text(column, row + 0.28, label, ha="center", va="center", color="#142A3C",
                      fontsize=9, fontweight="bold")
        status = "Reached goal" if replay.reached_goal else "Loop detected"
        axis.set_title(f"{algorithm}\n{status} · {replay.steps} moves · {len(replay.falls)} falls",
                       color="#142A3C", fontsize=12, pad=9)
        axis.spines[:].set_color("#CBD4DF")

    handles = [Patch(facecolor=color, label=label)
               for color, label in zip(terrain_colors[1:], ("Cliff", "Start (S)", "Goal (G)"))]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.51, 0.065))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100, help="independent runs per method (default: 100)")
    parser.add_argument("--episodes", type=int, default=500, help="training episodes per run (default: 500)")
    parser.add_argument("--alpha", type=float, default=0.5, help="learning rate (default: 0.5)")
    parser.add_argument("--epsilon", type=float, default=0.1, help="exploration probability (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="base random seed (default: 42)")
    parser.add_argument("--rows", type=int, default=4, help="grid height (default: 4)")
    parser.add_argument("--columns", type=int, default=12, help="grid width (default: 12)")
    parser.add_argument("--step-reward", type=float, default=-1, help="reward for a non-cliff step (default: -1)")
    parser.add_argument("--cliff-reward", type=float, default=-100, help="reward for entering the cliff (default: -100)")
    parser.add_argument("--plot", type=Path, default=Path(__file__).with_name("learning_curves.png"), help="output plot path")
    args = parser.parse_args()
    if args.runs < 1 or args.episodes < 1:
        parser.error("runs and episodes must be positive")
    if args.rows < 2 or args.columns < 3:
        parser.error("the grid requires at least 2 rows and 3 columns")
    if not 0 < args.alpha <= 1 or not 0 <= args.epsilon <= 1:
        parser.error("alpha must be in (0, 1] and epsilon in [0, 1]")
    if not math.isfinite(args.cliff_reward) or not args.cliff_reward < args.step_reward < 0:
        parser.error("rewards must satisfy cliff reward < step reward < 0 and be finite")

    env = CliffWalking(args.rows, args.columns, args.step_reward, args.cliff_reward)
    results = experiment(env, args)
    plot_learning_curves(results, env, args)

    tail = min(100, args.episodes)
    costs = episode_costs(results, env, tail)
    breakdown_path = args.plot.with_name(f"{args.plot.stem}_return_breakdown.png")
    paths_path = args.plot.with_name(f"{args.plot.stem}_greedy_paths.png")
    plot_return_breakdown(breakdown_path, costs, env, args, tail)
    plot_greedy_paths(paths_path, env, args)

    print(f"Mean over the last {tail} training episodes of each run")
    for algorithm, cost in costs.items():
        mean_steps = cost.step_cost / -env.step_reward
        print(f"{algorithm:>10}  return/episode {-cost.total:7.2f}"
              f"  steps/episode {mean_steps:6.2f}  cliff falls/100 episodes {100 * cost.mean_falls:6.2f}")
    for plot in (args.plot, breakdown_path, paths_path):
        print(f"Plot: {plot.resolve()}")


if __name__ == "__main__":
    main()
