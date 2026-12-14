"""Render Sarsa checkpoint GIFs, learning curves, and policy trajectories."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from racetrack import ACTION_DELTAS, Track, episode


def crash_steps(track, visits):
    """Find crash moves in a trajectory recorded without acceleration noise."""
    steps = []
    for i, ((x, y, vx, vy), action) in enumerate(visits, start=1):
        ax, ay = ACTION_DELTAS[action]
        if track.motion[x, y, vx + ax, vy + ay].kind == "crash":
            steps.append(i)
    return steps


class LearningAnimation:
    def __init__(self, track, epsilon, seed, max_steps=80):
        self.track = track
        self.epsilon = epsilon
        self.seed = seed
        self.max_steps = max_steps
        # Keep the start fixed so route changes reflect changes in the policy.
        self.start = track.starts[len(track.starts) // 2]
        self.checkpoints = []

    def capture(self, q, training_episodes, greedy_mean_steps):
        visits, steps, crashes, finished, positions = episode(
            self.track, q, random.Random(8000 + self.start[0]), 0.0,
            self.max_steps, failure_probability=0.0, start=self.start, record=True,
        )
        self.checkpoints.append({
            "training_episodes": training_episodes,
            "greedy_mean_steps": greedy_mean_steps,
            "steps": steps, "crashes": crashes, "finished": finished,
            "positions": positions, "visits": visits, "crash_steps": crash_steps(self.track, visits),
        })

    def save(self, path):
        if not self.checkpoints:
            raise ValueError("Capture at least one checkpoint before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _render(self, path)


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _render(animation, path):
    track = animation.track
    snapshots = animation.checkpoints
    scale, left, top = 14, 16, 86
    sidebar = left + track.width * scale + 24
    width = sidebar + 254
    height = max(top + track.height * scale + 52, 550)
    small, normal, title = _font(12), _font(14), _font(19)
    background = Image.new("RGB", (width, height), "#17232f")
    draw = ImageDraw.Draw(background)
    draw.text((left, 12), f"Sarsa learning | {track.name.title()} track",
              font=title, fill="white")
    for x, y in track.cells:
        xx, yy = left + x * scale, top + (track.height - 1 - y) * scale
        fill = "#edf1f5"
        if (x, y) in track.start_set:
            fill = "#56acef"
        if (x, y) in track.finishes:
            fill = "#6fcf83"
        draw.rectangle((xx, yy, xx + scale - 1, yy + scale - 1), fill=fill)
    draw.text((left, height - 34), "Blue: start   Green: finish   Red: car",
              font=small, fill="#d1dde8")

    final_episodes = snapshots[-1]["training_episodes"]
    values = [s["greedy_mean_steps"] for s in snapshots]
    low = max(0, min(values) - 1)
    high = max(max(values) + 1, low + 2)
    chart = (sidebar, 344, width - 22, 454)

    def chart_position(snapshot):
        return (chart[0] + (chart[2] - chart[0])
                * snapshot["training_episodes"] / max(final_episodes, 1),
                chart[3] - (chart[3] - chart[1])
                * (snapshot["greedy_mean_steps"] - low) / (high - low))

    def car_center(position):
        x, y = position
        return (left + (x + 0.5) * scale,
                top + (track.height - y - 0.5) * scale)

    frames, durations = [], []
    for checkpoint_index, snapshot in enumerate(snapshots):
        base = background.copy()
        d = ImageDraw.Draw(base)
        n = snapshot["training_episodes"]
        d.text((left, 42), f"Training episodes: {n:,} / {final_episodes:,}",
               font=normal, fill="white")
        d.rectangle((left, 68, width - 18, 73), fill="#344555")
        if final_episodes and n:
            d.rectangle((left, 68, left + (width - 18 - left) * n / final_episodes, 73),
                        fill="#56acef")
        lines = [
            "POLICY AT THIS CHECKPOINT",
            f"Checkpoint {checkpoint_index + 1} / {len(snapshots)}",
            f"Training exploration: {animation.epsilon:.2f}",
            f"Training seed: {animation.seed}",
            f"Fixed starting cell: {animation.start}",
            "Demo: greedy, action noise OFF",
        ]
        for i, line in enumerate(lines):
            d.text((sidebar, 91 + i * 24), line, font=small, fill="#d1dde8")
        d.text((sidebar, 291), "Noisy evaluation: mean steps", font=small, fill="white")
        d.text((sidebar, 310), f"{snapshot['greedy_mean_steps']:.2f} (500-step cap)",
               font=normal, fill="#56acef")
        d.rectangle(chart, outline="#637687")
        points = [chart_position(s) for s in snapshots[:checkpoint_index + 1]]
        if len(points) > 1:
            d.line(points, fill="#56acef", width=2)
        px, py = points[-1]
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill="#ffae6d")
        d.text((chart[0], chart[3] + 5), "0", font=small, fill="#d1dde8")
        d.text((chart[2] - 65, chart[3] + 5), f"{final_episodes:,} eps",
               font=small, fill="#d1dde8")
        d.text((sidebar, 488), "Episode 0 already has planned routes.",
               font=small, fill="#d1dde8")
        d.text((sidebar, 508), "Sarsa updates after each training step.",
               font=small, fill="#d1dde8")
        d.text((sidebar, 528), "Improvement need not be monotonic.",
               font=small, fill="#d1dde8")

        trail = base.copy()
        crashes_so_far = 0
        for step, position in enumerate(snapshot["positions"]):
            if step:
                td = ImageDraw.Draw(trail)
                previous = car_center(snapshot["positions"][step - 1])
                if step in snapshot["crash_steps"]:
                    crashes_so_far += 1
                    # A reset is a teleport, not a line driven across the track.
                    cx, cy = previous
                    td.line((cx - 5, cy - 5, cx + 5, cy + 5), fill="#e33440", width=2)
                    td.line((cx - 5, cy + 5, cx + 5, cy - 5), fill="#e33440", width=2)
                else:
                    td.line((previous, car_center(position)), fill="#f59150", width=3)
            frame = trail.copy()
            fd = ImageDraw.Draw(frame)
            cx, cy = car_center(position)
            fd.rectangle((cx - 6, cy - 4, cx + 6, cy + 4), fill="#e33440", outline="white")
            fd.rectangle((cx - 2, cy - 3, cx + 2, cy + 3), fill="#fbe0df")
            fd.text((sidebar, 243), f"Drive step: {step} | Crashes: {crashes_so_far}",
                    font=normal, fill="white")
            last = step == len(snapshot["positions"]) - 1
            status = "Driving"
            if last:
                status = "FINISHED" if snapshot["finished"] else f"STOPPED: {animation.max_steps}-step demo cap"
            fd.text((sidebar, 266), status, font=small,
                    fill="#6fcf83" if last and snapshot["finished"] else "#ffae6d")
            # Paletted frames keep the multi-checkpoint animation compact in memory.
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
            durations.append(700 if last else 450 if step == 0 else 100)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, disposal=2, optimize=False)


def track_background(ax, track):
    image = np.zeros((track.height, track.width, 3), dtype=float)
    image[:] = (0.13, 0.18, 0.23)
    for x, y in track.cells:
        image[y, x] = (0.92, 0.94, 0.96)
    for x, y in track.starts:
        image[y, x] = (0.34, 0.67, 0.95)
    for x, y in track.finishes:
        image[y, x] = (0.43, 0.81, 0.52)
    ax.imshow(image, origin="lower", interpolation="nearest")
    ax.set(xlim=(-0.5, track.width - 0.5), ylim=(-0.5, track.height - 0.5),
           xlabel="x cell", ylabel="y cell", aspect="equal")


def main_learning_figure(rows):
    """Two conditions on each track, including training and greedy evaluation."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.canvas.manager.set_window_title("Racetrack: main learning curves")
    epsilons = sorted({r["epsilon"] for r in rows})
    colors = ("#228B22", "#D62728", "#6b58a5")
    for column, name in enumerate(("left", "right")):
        for epsilon, color in zip(epsilons, colors):
            records = [r for r in rows if r["track"] == name and r["epsilon"] == epsilon]
            for row_index, metric in enumerate(("training_mean_steps", "greedy_mean_steps")):
                points = sorted({r["episodes"] for r in records
                                 if r[metric] != ""})
                centers, lows, highs = [], [], []
                for n in points:
                    values = np.asarray([r[metric] for r in records if r["episodes"] == n])
                    if row_index == 0:
                        center = float(np.mean(values))
                        # The comparison uses five seeds (95% Student t, 4 df).
                        half = 2.776445 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
                        low, high = center - half, center + half
                    else:
                        center = float(np.median(values))
                        low, high = np.quantile(values, (0.25, 0.75))
                    centers.append(center)
                    lows.append(low)
                    highs.append(high)
                ax = axes[row_index, column]
                ax.plot(points, centers, color=color, label=f"epsilon = {epsilon:.2f}")
                ax.fill_between(points, lows, highs, color=color, alpha=0.16)
        axes[0, column].set_title(f"{name.title()} track | training behavior")
        axes[1, column].set_title(f"{name.title()} track | greedy evaluation")
        for row_index in range(2):
            ax = axes[row_index, column]
            ax.set(xlabel="Training episodes", ylabel="Mean steps (capped at 500)")
            ax.grid(alpha=0.24)
            ax.legend(frameon=False)
    fig.suptitle("Sarsa racetrack learning\n"
                 "Top: seed means and 95% t intervals; bottom: seed median and IQR\n"
                 "Training and greedy evaluation both include 10% acceleration failure",
                 fontsize=12)
    return fig


def refinement_figure(rows, optimum):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig.canvas.manager.set_window_title("Racetrack: longer training")
    for ax, name in zip(axes, ("left", "right")):
        records = sorted((r for r in rows if r["track"] == name),
                         key=lambda r: r["episodes"])
        ax.plot([r["episodes"] for r in records],
                [r["greedy_mean_steps"] for r in records],
                color="#228B22", label="Sarsa greedy policy")
        if name in optimum:
            ax.axhline(optimum[name], color="#D62728", linestyle="--",
                       label="Model-based optimum")
        ax.set(title=f"{name.title()} track", xlabel="Training episodes",
               ylabel="Mean steps (capped at 500)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Longer Sarsa training | epsilon = 0.02, seed = 11\n"
                 "Greedy evaluation includes 10% acceleration failure", fontsize=12)
    return fig


def trajectory_figure(policies):
    phases = [suffix for suffix in ("", "_refined")
              if any(f"q_{name}{suffix}" in policies for name in ("left", "right"))]
    fig, axes = plt.subplots(len(phases), 2, squeeze=False,
                             figsize=(12, 7 if len(phases) == 1 else 10),
                             layout="constrained")
    fig.canvas.manager.set_window_title("Racetrack: trained policy trajectories")
    for row, suffix in enumerate(phases):
        for column, name in enumerate(("left", "right")):
            ax = axes[row, column]
            key = f"q_{name}{suffix}"
            if key not in policies:
                ax.set_visible(False)
                continue
            track = Track(name)
            track_background(ax, track)
            starts = track.starts if name == "left" else track.starts[::4]
            colors = plt.cm.plasma(np.linspace(0.12, 0.88, len(starts)))
            for start, color in zip(starts, colors):
                visits, steps, crashes, done, positions = episode(
                    track, policies[key], random.Random(8000 + start[0]), 0.0,
                    500, failure_probability=0.0, start=start, record=True,
                )
                xy = np.asarray(positions, dtype=float)
                # Break the line before each reset, keeping the restart cell.
                resets = crash_steps(track, visits)
                path = np.insert(xy, resets, np.nan, axis=0) if resets else xy
                status = f"{steps} steps" if done else "capped at 500"
                ax.plot(path[:, 0], path[:, 1], "-o", color=color, markersize=2,
                        linewidth=1.5, label=f"x={start[0]}: {status}, {crashes} crashes")
                ax.scatter(*start, s=25, color=color, edgecolor="black", zorder=5)
            label = "refined" if suffix else "main"
            ax.set_title(f"{name.title()} track | {label} policy")
            ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    fig.suptitle("Trained-policy examples | acceleration noise OFF\n"
                 "Blue = start; green = finish; dots = movement steps", fontsize=12)
    return fig


def display_figures(figures, seconds=None):
    """Display figures and wait for manual closure by default."""
    if not figures:
        return
    if plt.get_backend().lower() in {"agg", "pdf", "svg", "ps", "cairo", "template"}:
        plt.close("all")
        raise RuntimeError("Use an interactive Matplotlib backend (for example TkAgg) "
                           "to open graph windows. The PNGs were saved.")
    if seconds is None:
        plt.show()
    else:
        try:
            plt.show(block=False)
            plt.pause(seconds)
        finally:
            for figure in figures:
                plt.close(figure)
