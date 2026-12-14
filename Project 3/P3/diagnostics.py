"""Plot checkpoint landing outcomes and final Sarsa policies."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from matplotlib import patheffects, pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from sarsa import HEIGHT_BINS, HEIGHT_EDGES, VELOCITY_BINS, VELOCITY_EDGES, QTable, Replay
from vertical_sim import ACCELERATIONS


OUTCOME_NAMES = ("Gentle landing", "Hard landing", "Ceiling hit", "Timeout")
OUTCOME_COLORS = ("#23856D", "#E6A34F", "#7F609B", "#A5B3C5")
ACTION_NAMES = ("Lower thrust (−2 m/s²)", "Neutral thrust (0 m/s²)", "Higher thrust (+2 m/s²)")
ACTION_COLORS = ("#4A83AD", "#F1BC5D", "#21896F")
LOW_VISIT_COLOR = "#E6E9EF"
MIN_VISITS = 20
TEXT = "#455468"


class PolicySnapshot(NamedTuple):
    q: QTable
    visits: list[int]
    replay: Replay


def checkpoint_outcomes(rows, weight: float) -> tuple[list[int], np.ndarray]:
    """Return mean outcome fractions by checkpoint, with one vote per training seed."""
    by_episode = {}
    for row in rows:
        if row["penalty"] == weight:
            gentle = row["gentle_rate"]
            outcomes = gentle, row["touchdown_rate"] - gentle, row["ceiling_rate"], row["timeout_rate"]
            by_episode.setdefault(row["episodes"], []).append(outcomes)
    episodes = sorted(by_episode)
    return episodes, np.array([np.mean(by_episode[episode], axis=0) for episode in episodes])


def plot_landing_outcomes(path: Path, rows, weights, runs: int) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    figure.subplots_adjust(left=0.09, right=0.955, top=0.75, bottom=0.24, wspace=0.13)
    figure.text(0.09, 0.93, "Landing outcomes as Sarsa learns", fontsize=20, weight="bold")
    figure.text(0.09, 0.854, f"Greedy evaluation at training checkpoints  |  Mean across {runs} training seeds",
                fontsize=10, color=TEXT)
    for axis, weight in zip(axes, weights):
        episodes, fractions = checkpoint_outcomes(rows, weight)
        axis.stackplot(episodes, *(100 * fractions.T), colors=OUTCOME_COLORS,
                       baseline="zero", linewidth=0)
        axis.set(title=f"Speed penalty {weight:g}", xlabel="Training episodes",
                 xlim=(0, episodes[-1]), ylim=(0, 100), yticks=(0, 25, 50, 75, 100))
        axis.yaxis.set_major_formatter(PercentFormatter(100))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Share of evaluation attempts")
    handles = [Patch(facecolor=color, label=name) for color, name in zip(OUTCOME_COLORS, OUTCOME_NAMES)]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.05),
                  ncol=len(handles), frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def displayed_actions(q: QTable, visits: list[int]) -> np.ma.MaskedArray:
    shape = (HEIGHT_BINS, VELOCITY_BINS)
    # Like greedy_action, argmax selects the first action when values are tied.
    actions = np.argmax(q, axis=1).reshape(shape)
    return np.ma.array(actions, mask=np.asarray(visits).reshape(shape) < MIN_VISITS)


def plot_action_map(path: Path, policies: dict[float, PolicySnapshot], weights,
                    seed: int, episodes: int, start_height: float) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.22, wspace=0.13)
    figure.text(0.09, 0.94, "Actions Sarsa learned", fontsize=20, weight="bold")
    figure.text(0.09, 0.875, f"Final greedy policy  |  Seed {seed} after {episodes:,} training episodes per penalty",
                fontsize=10, color=TEXT)

    palette = ListedColormap(ACTION_COLORS)
    palette.set_bad(LOW_VISIT_COLOR)
    bounds = np.arange(len(ACCELERATIONS) + 1) - 0.5
    norm = BoundaryNorm(bounds, len(ACCELERATIONS))
    replay_color = "#152539"
    for axis, weight in zip(axes, weights):
        q, visits, replay = policies[weight]
        axis.pcolormesh(VELOCITY_EDGES, HEIGHT_EDGES, displayed_actions(q, visits),
                        cmap=palette, norm=norm, shading="flat")
        axis.axvline(0, color="#52647B", linewidth=1, linestyle=":", alpha=0.75)
        axis.plot([sample.velocity for sample in replay.samples],
                  [sample.height for sample in replay.samples],
                  color=replay_color, linewidth=1.8, marker="o", markersize=2.7, clip_on=False,
                  path_effects=[patheffects.Stroke(linewidth=3.6, foreground="white"), patheffects.Normal()])
        axis.set(title=f"Speed penalty {weight:g}", xlabel="Vertical velocity (m/s)",
                 xlim=(VELOCITY_EDGES[0], VELOCITY_EDGES[-1]), ylim=(0, HEIGHT_EDGES[-1]))
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Altitude (m)")
    handles = [Patch(facecolor=color, label=name) for color, name in zip(ACTION_COLORS, ACTION_NAMES)]
    handles += [Patch(facecolor=LOW_VISIT_COLOR, label=f"Fewer than {MIN_VISITS} visits"),
                Line2D([], [], color=replay_color, marker="o", markersize=3, label=f"{start_height:g} m replay")]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.075),
                  ncol=len(handles), fontsize=9, frameon=False)
    figure.text(0.09, 0.028, "Negative velocity means descending. Thrust labels show net acceleration after gravity.",
                fontsize=9, color=TEXT)
    figure.savefig(path, dpi=160)
    plt.close(figure)
