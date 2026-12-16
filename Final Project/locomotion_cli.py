"""Train, evaluate, or replay a MuJoCo walking policy."""

import argparse
import csv
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from locomotion_env import CONTROL_DT, CONTROL_HZ, PHYSICS_STEPS, WalkingConfig


def load_settings(path):
    return json.loads(path.read_text(encoding="utf-8"))


def condition(settings, name):
    return WalkingConfig(**(settings["settings"] | settings["conditions"][name]))


def evaluate(policy, env, episodes, seed, speed=None):
    records = []
    options = None if speed is None else {"target_speed": speed}
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode, options=options)
        errors = []
        forward_speeds = []
        episode_reward = 0.0
        while True:
            action, _ = policy.predict(observation, deterministic=True)
            observation, reward, fallen, completed, info = env.step(action)
            errors.append(info["speed_error"])
            forward_speeds.append(info["forward_speed"])
            episode_reward += reward
            if fallen or completed:
                break
        seconds = len(errors) * CONTROL_DT
        records.append({
            "seed": seed + episode,
            "target_speed": info["target_speed"],
            "mean_forward_speed": float(np.mean(forward_speeds)),
            "speed_mae": float(np.mean(errors)),
            "completed": int(completed),
            "seconds": seconds,
            "alternating_steps": info["alternating_steps"],
            "alternating_steps_per_second": info["alternating_steps"] / seconds,
            "distance": info["distance"],
            "return": episode_reward,
        })
    metrics = {
        "completion_rate": float(np.mean([record["completed"] for record in records])),
        **{
            key: float(np.mean([record[key] for record in records]))
            for key in ("target_speed", "mean_forward_speed", "speed_mae", "seconds",
                        "alternating_steps_per_second", "distance", "return")
        },
    }
    return metrics, records


def meets_threshold(metrics, threshold):
    return (
        metrics["completion_rate"] >= threshold["min_completion_rate"]
        and metrics["speed_mae"] <= threshold["max_speed_mae"]
        and metrics["alternating_steps_per_second"] >= threshold["min_alternating_steps_per_second"]
    )


class TrainingLog(BaseCallback):
    def __init__(self, output, eval_env, episodes, frequency, budget, seed, threshold):
        super().__init__()
        self.output = output
        self.eval_env = eval_env
        self.episodes = episodes
        self.frequency = frequency
        self.budget = budget
        self.seed = seed
        self.threshold = threshold
        self.history = []
        self.best_score = None
        self.next_eval = 0

    def log_checkpoint(self):
        metrics, _ = evaluate(self.model, self.eval_env, self.episodes, self.seed)
        row = {"steps": self.num_timesteps, **metrics, "meets_threshold": int(meets_threshold(metrics, self.threshold))}
        self.history.append(row)
        self.next_eval = (self.num_timesteps // self.frequency + 1) * self.frequency
        with (self.output / "learning.csv").open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row)
            if len(self.history) == 1:
                writer.writeheader()
            writer.writerow(row)

        score = (row["meets_threshold"], row["completion_rate"], -row["speed_mae"],
                 row["alternating_steps_per_second"])
        self.model.save(self.output / f"steps_{self.num_timesteps:08d}.zip")
        if self.best_score is None or score > self.best_score:
            self.model.save(self.output / "best.zip")
            self.best_score = score
        print(f"{self.num_timesteps:>9,} steps | speed {row['mean_forward_speed']:.3f} m/s "
              f"| error {row['speed_mae']:.3f} m/s | completed {row['completion_rate']:.0%} "
              f"| alternations {row['alternating_steps_per_second']:.2f}/s", flush=True)

    def _on_rollout_start(self):
        self.training_env.env_method("set_training_progress", self.num_timesteps / self.budget)
        if self.num_timesteps >= self.next_eval:
            self.log_checkpoint()

    def _on_step(self):
        return True

    def _on_training_end(self):
        if self.history[-1]["steps"] != self.num_timesteps:
            self.log_checkpoint()


def plot_history(history, path, thresholds, env_type):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 6.2), layout="constrained")
    steps = [row["steps"] / 1000 for row in history]
    series = (
        ("mean_forward_speed", "Forward speed (m/s)", "#2563a6", None),
        ("completion_rate", "Fall-free episodes", "#277b64", thresholds["min_completion_rate"]),
        ("alternating_steps_per_second", f"{env_type.gait_label}/s", "#a74f29",
         thresholds["min_alternating_steps_per_second"]),
    )
    for axis, (key, label, color, threshold) in zip(axes, series):
        axis.plot(steps, [row[key] for row in history], color=color, marker="o", label="Policy")
        if threshold is not None:
            axis.axhline(threshold, color="#64748b", linestyle="--", linewidth=1, label="Pilot criterion")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.22)
    axes[0].plot(steps, [row["target_speed"] for row in history], color="#64748b", linestyle="--",
                 linewidth=1, label="Command")
    axes[0].legend(loc="best")
    axes[1].set_ylim(-0.04, 1.06)
    axes[-1].set_xlabel("Training control steps (thousands)")
    figure.suptitle(f"{env_type.model_name} training checkpoints")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train(args, settings):
    config = condition(settings, args.condition)
    eval_name = args.eval_condition or ("pilot" if args.condition == "pilot" else "baseline")
    eval_config = condition(settings, eval_name)
    env = args.env_type(config)
    try:
        check_env(env)
    finally:
        env.close()
    output = args.output or args.run_dir / f"{args.condition}_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    envs = DummyVecEnv([partial(args.env_type, config) for _ in range(args.envs)])
    held_out = args.env_type(eval_config)
    parameters = {
        "n_steps": 256,
        "batch_size": 256,
        "n_epochs": 5,
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "policy_kwargs": {"net_arch": [128, 128], "log_std_init": -1.0},
    }
    (output / "run.json").write_text(json.dumps({
        "condition": args.condition, "evaluation_condition": eval_name,
        "training_config": asdict(config), "evaluation_config": asdict(eval_config),
        "seed": args.seed, "checkpoint_evaluation_seed": args.eval_seed,
        "parallel_envs": args.envs, "requested_control_steps": args.steps,
        "control_frequency_hz": CONTROL_HZ, "physics_substeps": PHYSICS_STEPS,
        "walking_threshold": settings["walking_threshold"], "ppo": parameters,
    }, indent=2) + "\n", encoding="utf-8")
    logger = TrainingLog(output, held_out, args.eval_episodes, args.eval_every,
                         args.steps, args.eval_seed, settings["walking_threshold"])
    start = time.monotonic()
    try:
        policy = PPO("MlpPolicy", envs, seed=args.seed, device="cpu", **parameters)
        policy.learn(total_timesteps=args.steps, callback=logger)
        policy.save(output / "final.zip")
    finally:
        held_out.close()
        envs.close()
    plot_history(logger.history, output / "learning.png", settings["walking_threshold"], args.env_type)
    first = next((row["steps"] for row in logger.history if row["meets_threshold"]), None)
    (output / "summary.json").write_text(json.dumps({
        "first_checkpoint_meeting_threshold": first,
        "actual_control_steps": logger.history[-1]["steps"],
        "elapsed_seconds": round(time.monotonic() - start, 1),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training artifacts to {output.resolve()}", flush=True)


def run_evaluation(args, settings):
    env = args.env_type(condition(settings, args.condition))
    try:
        policy = PPO.load(args.model, device="cpu")
        metrics, records = evaluate(policy, env, args.episodes, args.seed, args.speed)
    finally:
        env.close()
    metrics["meets_threshold"] = meets_threshold(metrics, settings["walking_threshold"])
    print(json.dumps(metrics, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "model": args.model.name, "condition": args.condition,
            "metrics": metrics, "episodes": records,
        }, indent=2) + "\n", encoding="utf-8")


def playback(policy, env, seed, speed):
    observation, info = env.reset(seed=seed, options=None if speed is None else {"target_speed": speed})
    yield info
    while True:
        action, _ = policy.predict(observation, deterministic=True)
        observation, _, fallen, completed, info = env.step(action)
        yield info
        if fallen or completed:
            return


def replay(args, settings):
    env = args.env_type(condition(settings, args.condition), render_mode="rgb_array" if args.video else None)
    policy = PPO.load(args.model, device="cpu")
    try:
        frames = playback(policy, env, args.seed, args.speed)
        if args.video:
            from imageio_ffmpeg import write_frames
            from PIL import Image, ImageDraw, ImageFont

            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = write_frames(str(args.video), (640, 480), fps=CONTROL_HZ, codec="libx264",
                                  pix_fmt_out="yuv420p", quality=8)
            writer.send(None)
            font = ImageFont.load_default(size=18)
            try:
                for frame, info in enumerate(frames):
                    image = Image.fromarray(env.render())
                    draw = ImageDraw.Draw(image)
                    draw.rounded_rectangle((12, 12, 628, 49), radius=7, fill="#172633")
                    label = (f"{frame * CONTROL_DT:4.1f} s  |  "
                             f"Target {info['target_speed']:.2f} m/s  |  "
                             f"Distance {info.get('distance', 0):.2f} m  |  "
                             f"{args.env_type.gait_label}: {info.get('alternating_steps', 0)}")
                    draw.text((23, 20), label, fill="#ffffff", font=font)
                    writer.send(image.tobytes())
            finally:
                writer.close()
            print(f"Saved {args.video.resolve()}")
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                camera = env.tracking_camera()
                with viewer.lock():
                    for key in ("type", "trackbodyid", "distance", "azimuth", "elevation"):
                        setattr(viewer.cam, key, getattr(camera, key))
                start = time.monotonic()
                for frame, _ in enumerate(frames):
                    if not viewer.is_running():
                        break
                    viewer.sync()
                    time.sleep(max(0.0, start + (frame + 1) * CONTROL_DT - time.monotonic()))
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.05)
    finally:
        env.close()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(env_type, project_dir):
    parser = argparse.ArgumentParser(description=f"Train, evaluate, or replay {env_type.model_name}.")
    parser.add_argument("--config", type=Path, default=project_dir / "conditions.json")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="train PPO and save periodic checkpoints")
    fit.add_argument("--condition", default="pilot")
    fit.add_argument("--eval-condition")
    fit.add_argument("--steps", type=positive_int, default=250_000)
    fit.add_argument("--envs", type=positive_int, default=4)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--eval-seed", type=int, default=20_000)
    fit.add_argument("--eval-episodes", type=positive_int, default=6)
    fit.add_argument("--eval-every", type=positive_int, default=25_000)
    fit.add_argument("--output", type=Path)
    fit.set_defaults(handler=train)

    assess = commands.add_parser("eval", help="evaluate a saved policy on fixed episode seeds")
    assess.add_argument("--episodes", type=positive_int, default=12)
    assess.add_argument("--output", type=Path)
    assess.set_defaults(handler=run_evaluation)

    play = commands.add_parser("replay", help="open the 3D viewer or record an MP4")
    play.add_argument("--video", type=Path)
    play.set_defaults(handler=replay)
    for command in (assess, play):
        command.add_argument("model", type=Path)
        command.add_argument("--condition", default="pilot")
        command.add_argument("--seed", type=int, default=10_000)
        command.add_argument("--speed", type=float, help="override the target speed in m/s")

    args = parser.parse_args()
    args.env_type = env_type
    args.run_dir = project_dir / "runs"
    settings = load_settings(args.config)
    for name in (args.condition, getattr(args, "eval_condition", None)):
        if name is not None and name not in settings["conditions"]:
            parser.error(f"unknown condition {name!r}. Choose from {', '.join(settings['conditions'])}")
    torch.set_num_threads(1)
    args.handler(args, settings)

