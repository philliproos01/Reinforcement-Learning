"""Shared physics, observations and rewards for forward walking tasks."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


CONTROL_HZ = 50
CONTROL_DT = 1 / CONTROL_HZ
PHYSICS_STEPS = 10


@dataclass(frozen=True)
class WalkingConfig:
    episode_seconds: float
    command_speed: tuple[float, float]
    push_impulse: float
    tracking_weight: float
    effort_weight: float
    upright_weight: float
    smoothness_weight: float
    gait_weight: float
    gait_period: float
    swing_height: float
    payload_fraction: float
    friction_range: tuple[float, float]
    motor_strength_range: tuple[float, float]
    observation_noise: float
    curriculum: bool

    def __post_init__(self):
        for name in ("command_speed", "friction_range", "motor_strength_range"):
            limits = tuple(getattr(self, name))
            if len(limits) != 2 or not np.isfinite(limits).all() or not 0 <= limits[0] <= limits[1]:
                raise ValueError(f"{name} must contain two ordered nonnegative values")
            if name != "command_speed" and limits[0] == 0:
                raise ValueError(f"{name} requires positive values")
            object.__setattr__(self, name, limits)
        for name in (
            "push_impulse", "tracking_weight", "effort_weight", "upright_weight",
            "smoothness_weight", "gait_weight", "payload_fraction", "observation_noise",
            "gait_period", "swing_height", "episode_seconds",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.episode_seconds < CONTROL_DT or self.gait_period == 0 or self.swing_height == 0:
            raise ValueError("Episode duration, gait period, and swing height must support a control step")


class WalkingEnv(gym.Env):
    """Common speed-commanded MuJoCo task for the two robot morphologies."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}
    minimum_height = 0.17
    height_scale = 0.30
    nominal_torque = 5.0
    camera_distance = 1.25
    camera_azimuth = 65
    camera_elevation = -12

    def __init__(self, config: WalkingConfig, model_path: Path, torso: str, render_mode=None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model.opt.timestep = CONTROL_DT / PHYSICS_STEPS
        self.data = mujoco.MjData(self.model)
        self._renderer = None
        self.torso = self.model.body(torso).id
        self.floor = self.model.geom("floor").id
        self.fall_geoms = None

    def _setup_task(self):
        self._foot_side = {
            int(geom): side for side, geoms in enumerate(self.foot_geoms) for geom in geoms
        }
        self._sole_geom = np.asarray([geoms[0] for geoms in self.foot_geoms])
        config = self.config
        self._nominal_mass = self.model.body_mass[self.torso]
        self._total_mass = self.model.body_mass.sum()
        self._nominal_friction = self.model.geom_friction[self.floor].copy()
        # Give floor friction priority over the default friction on the feet.
        self.model.geom_priority[self.floor] = 1
        self._nominal_gain = self.model.actuator_gainprm[self.actuators].copy()
        self._nominal_bias = self.model.actuator_biasprm[self.actuators].copy()
        self._nominal_force = self.model.actuator_forcerange[self.actuators].copy()
        self._randomizes_mass = config.payload_fraction > 0
        self._episode_steps = round(config.episode_seconds * CONTROL_HZ)
        self._difficulty = 0.0 if config.curriculum else 1.0

        joint_count = len(self.actuators)
        observation_count = 16 + 3 * joint_count + len(self.foot_geoms)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(joint_count,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(observation_count,), dtype=np.float32)

    def set_training_progress(self, fraction):
        """Expand speed range and pushes from easy to full during a curriculum run."""
        if self.config.curriculum:
            self._difficulty = float(np.clip(fraction / 0.6, 0, 1))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        config = self.config
        random = self.np_random
        if self._randomizes_mass:
            payload = random.uniform(0, config.payload_fraction) * self._total_mass
            self.model.body_mass[self.torso] = self._nominal_mass + payload
            mujoco.mj_setConst(self.model, self.data)
        self.model.geom_friction[self.floor] = self._nominal_friction * random.uniform(*config.friction_range)
        strength = random.uniform(*config.motor_strength_range)
        self.model.actuator_gainprm[self.actuators] = self._nominal_gain * strength
        self.model.actuator_biasprm[self.actuators] = self._nominal_bias * strength
        self.model.actuator_forcerange[self.actuators] = self._nominal_force * strength

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._home
        self.data.qpos[self.qpos_ids] += random.uniform(-0.012, 0.012, len(self.actuators))
        self.data.qvel[:6] = random.uniform(-0.02, 0.02, 6)
        self.data.ctrl[:] = self._home_ctrl
        mujoco.mj_forward(self.model, self.data)

        low, high = config.command_speed
        easy = min(low, 0.12)
        self._episode_difficulty = self._difficulty
        low = easy + self._episode_difficulty * (low - easy)
        high = easy + self._episode_difficulty * (high - easy)
        self.command = float(random.uniform(low, high))
        if options and "target_speed" in options:
            self.command = float(options["target_speed"])
            if not np.isfinite(self.command) or self.command < 0:
                raise ValueError("target_speed must be finite and nonnegative")
        self._push_steps = set(range(CONTROL_HZ + int(random.integers(CONTROL_HZ)),
                                     self._episode_steps, 2 * CONTROL_HZ))
        self._phase_offset = np.pi * int(random.integers(2))
        self._step = 0
        self._previous_action = np.zeros(self.action_space.shape)
        self._contacts, _ = self._ground_contacts()
        self._candidate_support = -1
        self._support_frames = 0
        self._last_support = -1
        self._alternations = 0
        return self._observation(), {"target_speed": self.command}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.data.ctrl[self.actuators] = self._neutral_legs + self._action_scale * action
        old_x = self.data.qpos[0]
        old_feet = self.data.geom_xpos[self._sole_geom, :2].copy() if self.config.gait_weight else None
        self._step += 1

        self.data.xfrc_applied[self.torso] = 0
        if self.config.push_impulse and self._step in self._push_steps:
            direction = self.np_random.uniform(-np.pi, np.pi)
            force = self.config.push_impulse * self._episode_difficulty / CONTROL_DT
            self.data.xfrc_applied[self.torso, :2] = force * np.array([np.cos(direction), np.sin(direction)])
        mujoco.mj_step(self.model, self.data, nstep=PHYSICS_STEPS)
        mujoco.mj_forward(self.model, self.data)

        speed = (self.data.qpos[0] - old_x) / CONTROL_DT
        speed_error = abs(speed - self.command)
        upright = self.data.xmat[self.torso, 8]
        self._contacts, body_hit_ground = self._ground_contacts()
        self._track_alternating_support()
        fallen = bool(body_hit_ground or self.data.qpos[2] < self.minimum_height or upright < 0.70)
        timed_out = not fallen and self._step >= self._episode_steps

        config = self.config
        effort = np.mean(np.square(self.data.actuator_force[self.actuators] / self.nominal_torque))
        reward = (config.tracking_weight * np.exp(-np.square(speed_error / 0.16))
                  + 0.15 * upright + 0.25 * np.clip(speed / 0.20, -1, 1)
                  - config.effort_weight * effort)
        if config.upright_weight:
            heading_error = 1 - self.data.xmat[self.torso, 0]
            reward -= config.upright_weight * (1 - upright + heading_error + 0.6 * abs(self.data.qvel[1]))
        if config.smoothness_weight:
            reward -= config.smoothness_weight * np.mean(np.square(action - self._previous_action))
        if config.gait_weight:
            reward += config.gait_weight * self._gait_reward(old_feet)
        if fallen:
            reward -= 3.0

        self._previous_action = action
        info = {
            "target_speed": self.command,
            "forward_speed": float(speed),
            "speed_error": float(speed_error),
            "alternating_steps": self._alternations,
            "distance": float(self.data.qpos[0]),
        }
        return self._observation(), float(reward), fallen, timed_out, info

    def _ground_contacts(self):
        feet = np.zeros(len(self.foot_geoms), dtype=bool)
        body_hit_ground = False
        for contact in self.data.contact:
            geom1, geom2 = contact.geom
            if self.floor not in (geom1, geom2):
                continue
            other = geom2 if geom1 == self.floor else geom1
            side = self._foot_side.get(other)
            if side is None:
                body_hit_ground |= self.fall_geoms is None or other in self.fall_geoms
            else:
                feet[side] = True
        return feet, body_hit_ground

    def _track_alternating_support(self):
        support = self._support_group()
        if support != self._candidate_support:
            self._candidate_support = support
            self._support_frames = 0
        self._support_frames += 1
        if support >= 0 and self._support_frames == 3 and self._last_support != support:
            if self._last_support >= 0:
                self._alternations += 1
            self._last_support = support

    def _phase(self):
        return 2 * np.pi * self._step * CONTROL_DT / self.config.gait_period + self._phase_offset

    def _observation(self):
        torso_frame = self.data.xmat[self.torso].reshape(3, 3)
        sensed = np.concatenate((
            [self.data.qpos[2] / self.height_scale, self.data.qpos[1] / 0.50],
            torso_frame[2], torso_frame[:2, 0],
            self.data.qvel[:3] / 0.50, self.data.qvel[3:6] / 5.0,
            (self.data.qpos[self.qpos_ids] - self._neutral_legs) / self._action_scale,
            self.data.qvel[self.qvel_ids] / 10.0,
        ))
        if self.config.observation_noise:
            sensed += self.np_random.normal(0, self.config.observation_noise, sensed.shape)
        phase = self._phase()
        obs = np.concatenate((sensed, self._contacts, self._previous_action,
                              [self.command / 0.40, np.sin(phase), np.cos(phase)]))
        return np.clip(obs, -10, 10).astype(np.float32)

    def tracking_camera(self):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = self.torso
        camera.distance = self.camera_distance
        camera.azimuth = self.camera_azimuth
        camera.elevation = self.camera_elevation
        return camera

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._camera = self.tracking_camera()
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
