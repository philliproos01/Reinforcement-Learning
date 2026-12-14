"""A one-dimensional landing simulator with constant acceleration per step."""

import math
from typing import NamedTuple


DT = 0.25  # seconds
CEILING = 10.0  # meters
ACCELERATIONS = (-2.0, 0.0, 2.0)  # net vertical acceleration after gravity, m/s²


class Step(NamedTuple):
    height: float
    velocity: float
    duration: float
    outcome: str | None


def _contact(distance: float, velocity: float, acceleration: float,
             end_distance: float) -> tuple[float, float] | None:
    """Return the time and speed of first contact with a boundary, if any."""
    # A trajectory can briefly cross a boundary and return within one step.
    turns_in_step = acceleration > 0 and -acceleration * DT < velocity < 0
    if end_distance > 0 and not (
        turns_in_step and distance <= velocity**2 / (2 * acceleration)
    ):
        return None
    speed = math.sqrt(max(0.0, velocity**2 - 2 * acceleration * distance))
    # Express the descending root without subtracting nearly equal numbers.
    if velocity >= 0:
        time = -(velocity + speed) / acceleration
    else:
        time = 2 * distance / (speed - velocity)
    return min(DT, time), speed


def advance(height: float, velocity: float, action: int) -> Step:
    """Advance a state strictly between the ground and ceiling by one command."""
    acceleration = ACCELERATIONS[action]
    end_height = height + velocity * DT + 0.5 * acceleration * DT**2
    ground = _contact(height, velocity, acceleration, end_height)
    if ground is not None:
        duration, speed = ground
        return Step(0.0, -speed, duration, "touchdown")

    ceiling = _contact(CEILING - height, -velocity, -acceleration, CEILING - end_height)
    if ceiling is not None:
        duration, speed = ceiling
        return Step(CEILING, speed, duration, "ceiling")

    return Step(end_height, velocity + acceleration * DT, DT, None)
