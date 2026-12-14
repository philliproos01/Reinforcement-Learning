"""Tabular one-step Sarsa and greedy evaluation for the vertical simulator."""

import random
from typing import NamedTuple

from vertical_sim import ACCELERATIONS, CEILING, DT, Step, advance


MAX_STEPS = 80
STEP_COST = 0.15
CEILING_COST = 8.0
GENTLE_SPEED = 1.0  # m/s, an experimental threshold
FINE_HEIGHT_BINS = 8  # The first meter has eight bins; higher meters have four.
HEIGHT_BINS_PER_METER = 4
HEIGHT_EDGES = (
    tuple(i / FINE_HEIGHT_BINS for i in range(FINE_HEIGHT_BINS))
    + tuple(1 + i / HEIGHT_BINS_PER_METER
            for i in range(int((CEILING - 1) * HEIGHT_BINS_PER_METER) + 1))
)
FIRST_VELOCITY_CENTER = -7.0
VELOCITY_BIN_WIDTH = 0.5
VELOCITY_EDGES = tuple(FIRST_VELOCITY_CENTER + (i - 0.5) * VELOCITY_BIN_WIDTH for i in range(30))
HEIGHT_BINS = len(HEIGHT_EDGES) - 1
VELOCITY_BINS = len(VELOCITY_EDGES) - 1
QTable = list[list[float]]


class Trial(NamedTuple):
    outcome: str
    seconds: float
    speed: float | None


class FlightSample(NamedTuple):
    seconds: float
    height: float
    velocity: float


class Replay(NamedTuple):
    trial: Trial
    samples: list[FlightSample]


def new_q() -> QTable:
    return [[0.0] * len(ACCELERATIONS) for _ in range(HEIGHT_BINS * VELOCITY_BINS)]


def state_index(height: float, velocity: float) -> int:
    # Finer height bins in the last meter give the policy more room to flare.
    if height < 1:
        height_bin = int(height * FINE_HEIGHT_BINS)
    else:
        height_bin = FINE_HEIGHT_BINS + int((height - 1) * HEIGHT_BINS_PER_METER)
    nearest_velocity = int((velocity - FIRST_VELOCITY_CENTER) / VELOCITY_BIN_WIDTH + 0.5)
    velocity_bin = min(VELOCITY_BINS - 1, max(0, nearest_velocity))
    return height_bin * VELOCITY_BINS + velocity_bin


def reward(step: Step, speed_penalty: float) -> float:
    if step.outcome == "touchdown":
        return -STEP_COST - speed_penalty * step.velocity**2
    if step.outcome == "ceiling":
        return -STEP_COST - CEILING_COST
    return -STEP_COST


def greedy_action(values: list[float]) -> int:
    return values.index(max(values))


def behavior_action(values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(ACCELERATIONS))
    return greedy_action(values)


def train_episode(q: QTable, start: tuple[float, float], speed_penalty: float,
                  alpha: float, epsilon: float, rng: random.Random, *,
                  visits: list[int] | None = None) -> None:
    height, velocity = start
    index = state_index(height, velocity)
    action = behavior_action(q[index], epsilon, rng)
    for _ in range(MAX_STEPS):
        if visits is not None:
            visits[index] += 1
        step = advance(height, velocity, action)
        target = reward(step, speed_penalty)
        if step.outcome is None:
            next_index = state_index(step.height, step.velocity)
            next_action = behavior_action(q[next_index], epsilon, rng)
            # Gamma is 1. The rollout cap is a truncation, so keep the bootstrap.
            target += q[next_index][next_action]
        q[index][action] += alpha * (target - q[index][action])
        if step.outcome is not None:
            return
        height, velocity = step.height, step.velocity
        index, action = next_index, next_action


def evaluate_trial(q: QTable, start: tuple[float, float], *,
                   trace: list[FlightSample] | None = None) -> Trial:
    height, velocity = start
    if trace is not None:
        trace.append(FlightSample(0.0, height, velocity))
    for step_number in range(MAX_STEPS):
        action = greedy_action(q[state_index(height, velocity)])
        step = advance(height, velocity, action)
        seconds = step_number * DT + step.duration
        if trace is not None:
            trace.append(FlightSample(seconds, step.height, step.velocity))
        if step.outcome is not None:
            speed = -step.velocity if step.outcome == "touchdown" else None
            return Trial(step.outcome, seconds, speed)
        height, velocity = step.height, step.velocity
    return Trial("timeout", MAX_STEPS * DT, None)


def record_replay(q: QTable, start: tuple[float, float]) -> Replay:
    trace = []
    trial = evaluate_trial(q, start, trace=trace)
    return Replay(trial, trace)
