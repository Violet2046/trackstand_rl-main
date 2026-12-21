"""Trackstand v3 deployment contract: the 16-channel, torque-action v2 policy.

The 2026-12 v2 policy observes body-frame linear velocity, spawn-relative
displacement and heading on top of the eleven channels v1 already deploys. The
bike has an IMU (quaternion + gyro) and two motor encoders and nothing else, so
three of those channels are estimated here:

  heading     IMU quaternion yaw minus the episode's spawn yaw (no magnetometer)
  lin_vel     rear-wheel rolling speed, gain-corrected and low-pass filtered
  offset      dead-reckoned from that velocity and the IMU yaw

The rear action on this contract is a normalised torque, exactly as v1 deploys,
and the steering limit is the 45-degree human trackstand angle, not v1's 90.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .contracts import (
    FALL_ANGLE_RAD,
    POLICY_DT_S,
    POLICY_RATE_HZ,
    normalize_quaternion_xyzw,
    physx_revolute_angle,
    quaternion_inverse_xyzw,
    rotate_vector_xyzw,
)

TASK = "Trackstand-Balance-v2"
COMMAND_TOPIC = "/trackstand/motor_command_v3"
COMMAND_LABEL = "motor_command_torque_v3:enable,steering_target_rad,drive_torque_nm"

OBSERVATION_NAMES = (
    "gravity_y", "gravity_z",
    "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "lin_vel_x", "lin_vel_y",
    "offset_x", "offset_y",
    "steering_pos", "drive_pos",
    "steering_vel", "drive_vel",
    "sin_steer", "cos_steer",
    "heading",
)
OBSERVATION_SIZE = len(OBSERVATION_NAMES)
ACTION_SIZE = 2

# Training scales (isaaclab mdp/stationary/observations.py): body velocity in
# metres per second times 20, spawn-relative displacement in metres times 10.
LINEAR_VELOCITY_SCALE = 20.0
DISPLACEMENT_SCALE = 10.0

# The human-mode task limits the bar to +-45 deg: Huang 2012 held exactly 45 deg
# and a rider does the same; 90 deg lets the bike rest on a sideways front wheel.
STEERING_ACTION_SCALE_RAD = 0.7854
STEERING_VELOCITY_LIMIT_RAD_S = 23.9
DRIVE_ACTION_SCALE_NM = 6.28
DRIVE_EFFORT_LIMIT_NM = 6.28
STEERING_EFFORT_LIMIT_NM = 5.6
STEERING_KP_NM_PER_RAD = 10.0
STEERING_KD_NM_S_PER_RAD = 0.2

# A trackstand never travels faster than the 0.5 m task drift bound in 30 s; this
# cap only removes free-spin transients (measured up to 2.4 m/s of wheel surface
# speed while the frame moved at 0.1 m/s).
MAX_PLAUSIBLE_SPEED_M_S = 1.0

# Rolling radius of the rear wheel (its mesh radius). 0.1028 m is the bounding
# sphere of the same mesh, not the radius the tyre rolls on.
WHEEL_ROLLING_RADIUS_M = 0.0707
# Measured in MuJoCo on the solved torque policy: steady-state wheel surface speed
# tracks the body-frame velocity 0.88:1 with correlation 0.91, while a free-spin
# transient reaches 2 m/s. The gain and the filter are what turn that into a usable
# observation; see docs/V3_DEPLOYMENT.md for the ablation table.
DEFAULT_VELOCITY_GAIN = 0.88
DEFAULT_VELOCITY_FILTER_TAU_S = 0.05


def wrap_to_pi(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_from_quaternion_xyzw(quaternion: np.ndarray) -> float:
    """ZYX yaw of an xyzw quaternion, matching the training env's orientation."""
    q = normalize_quaternion_xyzw(quaternion)
    x, y, z, w = (float(value) for value in q)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass
class V3ObservationEstimator:
    """The five channels the bike cannot measure, from sensors it has.

    ``heading_rad`` is the IMU quaternion yaw relative to the episode start, which
    is alias-free unlike a host-side gyro integral (the trained estimate integrates
    at 1200 Hz; at 50 Hz the same integral random-walks).

    ``lin_vel`` and ``offset`` are the weak channels. Wheel odometry is the only
    velocity sensor on the bike and the rear wheel slips during a trackstand, so
    the estimate is gain-corrected and low-pass filtered instead of raw.
    """

    wheel_radius_m: float = WHEEL_ROLLING_RADIUS_M
    velocity_gain: float = DEFAULT_VELOCITY_GAIN
    velocity_filter_tau_s: float = DEFAULT_VELOCITY_FILTER_TAU_S
    yaw_spawn_rad: float | None = None
    offset_m: np.ndarray = field(default_factory=lambda: np.zeros(2))
    linear_velocity_m_s: float = 0.0
    previous_velocity_m_s: float = 0.0
    previous_time_s: float | None = None

    def __post_init__(self) -> None:
        if (not math.isfinite(self.wheel_radius_m) or self.wheel_radius_m <= 0.0
                or not math.isfinite(self.velocity_gain) or self.velocity_gain <= 0.0
                or not math.isfinite(self.velocity_filter_tau_s) or self.velocity_filter_tau_s < 0.0):
            raise ValueError("wheel radius and velocity gain must be positive; the filter time may be zero")

    def reset(self, world_from_bike_xyzw: np.ndarray, now_s: float) -> None:
        """Latch the spawn yaw and clear the odometry at the start of an episode."""
        if not math.isfinite(now_s):
            raise ValueError("episode time must be finite")
        self.yaw_spawn_rad = yaw_from_quaternion_xyzw(world_from_bike_xyzw)
        self.offset_m = np.zeros(2, dtype=np.float64)
        self.linear_velocity_m_s = 0.0
        self.previous_velocity_m_s = 0.0
        self.previous_time_s = float(now_s)

    def heading(self, world_from_bike_xyzw: np.ndarray) -> float:
        if self.yaw_spawn_rad is None:
            raise ValueError("estimator has not been reset for this episode")
        return wrap_to_pi(yaw_from_quaternion_xyzw(world_from_bike_xyzw) - self.yaw_spawn_rad)

    def update(self, world_from_bike_xyzw: np.ndarray, rear_wheel_velocity_rad_s: float, now_s: float) -> None:
        """Advance the velocity filter and the dead-reckoned displacement."""
        if self.previous_time_s is None:
            raise ValueError("estimator has not been reset for this episode")
        if not math.isfinite(now_s) or not math.isfinite(rear_wheel_velocity_rad_s):
            raise ValueError("time and wheel velocity must be finite")
        dt = float(now_s - self.previous_time_s)
        if dt < 0.0:
            raise ValueError("estimator time moved backwards")
        raw = float(np.clip(rear_wheel_velocity_rad_s * self.wheel_radius_m * self.velocity_gain,
                            -MAX_PLAUSIBLE_SPEED_M_S, MAX_PLAUSIBLE_SPEED_M_S))
        if self.velocity_filter_tau_s > 0.0 and dt > 0.0:
            alpha = dt / (self.velocity_filter_tau_s + dt)
            self.linear_velocity_m_s += alpha * (raw - self.linear_velocity_m_s)
        elif dt >= POLICY_DT_S:
            self.linear_velocity_m_s = raw
        if dt > 0.0:
            midpoint = 0.5 * (self.linear_velocity_m_s + self.previous_velocity_m_s)
            heading = self.heading(world_from_bike_xyzw)
            self.offset_m = self.offset_m + np.array(
                [math.cos(heading) * midpoint, math.sin(heading) * midpoint]
            ) * dt
        self.previous_velocity_m_s = self.linear_velocity_m_s
        self.previous_time_s = float(now_s)

    @property
    def linear_velocity_body_m_s(self) -> np.ndarray:
        """Body-frame velocity: forward from the wheel, lateral not measurable."""
        return np.array([self.linear_velocity_m_s, 0.0], dtype=np.float64)


def build_observation_v3(
    world_from_bike_xyzw: np.ndarray,
    body_rate_rad_s: np.ndarray,
    steering_position_rad: float,
    rear_wheel_position_rad: float,
    steering_velocity_rad_s: float,
    rear_wheel_velocity_rad_s: float,
    heading_rad: float,
    linear_velocity_body_m_s: np.ndarray,
    offset_m: np.ndarray,
) -> np.ndarray:
    """Assemble the 16-channel v3 observation in the training order."""
    world_from_bike = normalize_quaternion_xyzw(world_from_bike_xyzw)
    gravity_body = rotate_vector_xyzw(
        quaternion_inverse_xyzw(world_from_bike), np.array([0.0, 0.0, -1.0])
    )
    rates = np.asarray(body_rate_rad_s, dtype=np.float64)
    if rates.shape != (3,):
        raise ValueError("body_rate_rad_s must have three values")
    velocity = np.asarray(linear_velocity_body_m_s, dtype=np.float64)
    offset = np.asarray(offset_m, dtype=np.float64)
    if velocity.shape != (2,) or offset.shape != (2,):
        raise ValueError("linear velocity and displacement must have two values")
    steering_position_rad = float(steering_position_rad)
    sin_steer, cos_steer = (
        (math.sin(steering_position_rad), math.cos(steering_position_rad))
        if math.isfinite(steering_position_rad) else (math.nan, math.nan)
    )
    observation = np.array(
        [
            gravity_body[1],
            gravity_body[2],
            rates[0],
            rates[1],
            rates[2],
            velocity[0] * LINEAR_VELOCITY_SCALE,
            velocity[1] * LINEAR_VELOCITY_SCALE,
            offset[0] * DISPLACEMENT_SCALE,
            offset[1] * DISPLACEMENT_SCALE,
            steering_position_rad,
            physx_revolute_angle(float(rear_wheel_position_rad)),
            float(steering_velocity_rad_s),
            float(rear_wheel_velocity_rad_s),
            sin_steer,
            cos_steer,
            wrap_to_pi(float(heading_rad)),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(observation, nan=0.0, posinf=0.0, neginf=0.0)


def scale_policy_action_v3(
    raw_action: np.ndarray,
    max_steering_target_rad: float = STEERING_ACTION_SCALE_RAD,
) -> tuple[float, float]:
    """Bound Beta means to a 45-degree steering target and a rear torque in N m."""
    action = np.asarray(raw_action, dtype=np.float32)
    if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1.0):
        raise ValueError("v3 requires two bounded Beta means")
    if not math.isfinite(max_steering_target_rad) or max_steering_target_rad != STEERING_ACTION_SCALE_RAD:
        raise ValueError("v3 steering target limit must equal 0.7854 rad")
    steering = float(np.clip(float(action[0]) * STEERING_ACTION_SCALE_RAD,
                             -max_steering_target_rad, max_steering_target_rad))
    drive = float(action[1]) * DRIVE_ACTION_SCALE_NM
    return steering, drive


def validate_policy_manifest_v3(model_path) -> dict:
    """Read the v3 sidecar and prove the export belongs to the 16-channel contract."""
    path = Path(model_path)
    sidecar = path.with_suffix(".contract.json")
    if not sidecar.is_file():
        raise ValueError(f"v3 policy needs its {sidecar.name} sidecar beside the ONNX")
    manifest = json.loads(sidecar.read_text())
    if manifest.get("task") != TASK or manifest.get("drive_action") != "torque":
        raise ValueError("Expected the v3 torque policy on Trackstand-Balance-v2")
    if tuple(manifest.get("observations", ())) != OBSERVATION_NAMES:
        raise ValueError("v3 policy observation ordering differs from the 16-channel contract")
    if manifest.get("scales_baked_into_onnx") is not False:
        raise ValueError("v3 ONNX must export normalized actions; scales are applied on the host")
    expected = {
        "steering_action_scale_rad": STEERING_ACTION_SCALE_RAD,
        "steering_velocity_limit_rad_s": STEERING_VELOCITY_LIMIT_RAD_S,
        "drive_torque_scale_nm": DRIVE_ACTION_SCALE_NM,
        "drive_effort_limit_nm": DRIVE_EFFORT_LIMIT_NM,
        "linear_velocity_scale": LINEAR_VELOCITY_SCALE,
        "displacement_scale": DISPLACEMENT_SCALE,
    }
    for name, value in expected.items():
        supplied = manifest.get(name)
        if not isinstance(supplied, (int, float)) or not math.isclose(supplied, value, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"v3 policy contract mismatch: {name}")
    if manifest.get("policy_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("v3 policy contract checksum mismatch")
    return manifest


__all__ = [
    "COMMAND_LABEL", "COMMAND_TOPIC", "DISPLACEMENT_SCALE", "DEFAULT_VELOCITY_FILTER_TAU_S",
    "DEFAULT_VELOCITY_GAIN", "DRIVE_ACTION_SCALE_NM", "DRIVE_EFFORT_LIMIT_NM", "FALL_ANGLE_RAD",
    "LINEAR_VELOCITY_SCALE", "MAX_PLAUSIBLE_SPEED_M_S", "OBSERVATION_NAMES", "OBSERVATION_SIZE",
    "POLICY_DT_S", "POLICY_RATE_HZ",
    "STEERING_ACTION_SCALE_RAD", "STEERING_EFFORT_LIMIT_NM", "STEERING_KD_NM_S_PER_RAD",
    "STEERING_KP_NM_PER_RAD", "STEERING_VELOCITY_LIMIT_RAD_S", "TASK", "V3ObservationEstimator",
    "WHEEL_ROLLING_RADIUS_M", "build_observation_v3", "validate_policy_manifest_v3",
    "wrap_to_pi", "yaw_from_quaternion_xyzw",
]
