"""Trackstand-Balance-v2 contract, read from the Isaac task on 2026-11-03.

Keep a lightweight, Isaac-free runtime. The parity tests compare these values
and equations against the actual training sources; do not import Isaac Sim on Pi.
The reward also charges time spent above FAST_STEER_SPEED_THRESHOLD.
"""

import math
from pathlib import Path

TASK = "Trackstand-Balance-v2"
OBSERVATIONS = (
    "gravity_y", "gravity_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "lin_vel_x", "lin_vel_y", "offset_x", "offset_y",
    "steering_pos", "drive_pos", "steering_vel", "drive_vel", "sin_steer", "cos_steer",
    "heading",
)
PHYSICS_DT = 1.0 / 1200.0
CONTROL_DT = 0.02
DECIMATION = 24
MAX_STEPS = 1500
SPAWN_Z = -0.016
# The bike's only velocity sensor is the rear-wheel encoder. The deployed v3 policy
# estimates the body-frame velocity from it (rolling radius x wheel speed, gain
# corrected, 50 ms low-pass) and dead-reckons the spawn displacement from that and
# the yaw estimate; training sees the same estimator, so neither side gets the
# simulator's ground-truth velocity. Constants match deploy/contracts_v3.py.
WHEEL_ROLLING_RADIUS_M = 0.0707
ODOMETRY_VELOCITY_GAIN = 0.88
ODOMETRY_FILTER_TAU_S = 0.05
MAX_ODOMETRY_SPEED_M_S = 1.0

# 45 deg: the human/robot trackstand steering angle (Huang 2012), not the 90 deg
# servo range that lets the bike rest against a sideways front wheel.
STEER_POSITION_LIMIT = 0.7854
STEER_SCALE = 1.57  # normalized action -> radians; the clip above bounds the target
# Torque channel (Wang 2024): the rear action is a normalized TORQUE, exactly as the
# Isaac JointEffortAction writes it. There is no velocity target, no PI and no command
# lag; a velocity loop would reject the micro-forces a trackstand is built from.
DRIVE_ACTION = "torque"
PHYSICS_RATE_MULTIPLE_HZ = 200.0  # retained diagnostic tick rate; the drive no longer has a sub-tick loop
DRIVE_SCALE = 6.28  # N m per normalized rear action
DRIVE_EFFORT_LIMIT = DRIVE_TORQUE_LIMIT = 6.28
STEER_EFFORT_LIMIT = 5.6
STEER_SPEED_LIMIT = STEER_SLEW_RATE = 23.9
FAST_STEER_SPEED_THRESHOLD = 12.0
DRIVE_SPEED_LIMIT = 61.6  # datalog/limit reference only; the torque channel has no target
STEER_KP, STEER_KD = 10.0, 0.2
DRIVE_KP, DRIVE_KD = 0.0, 0.0  # pure torque source; the drive PI belonged to the velocity channel
STEER_FRICTION = 0.046036056104
STEER_VISCOUS_FRICTION = 0.000910713492
DRIVE_FRICTION = 0.106
DRIVE_VISCOUS_FRICTION = 0.0  # Resolved simulator default, not proof physical B is exactly zero.
# 16 channels: gravity(2), body gyro(3), body linear velocity(2), spawn offset(2),
# steer, rear wheel, steer rate, wheel rate, sin/cos, heading. Isaac applies noise only
# to the first five IMU channels, so the rest stay zero to keep the two engines matched.
OBS_NOISE_STD = (0.001, 0.001, 0.0012, 0.0012, 0.0012) + (0.,) * 11
OBS_DIM = len(OBS_NOISE_STD)
FALL_ANGLE = YAW_LIMIT = 0.5236
DRIFT_LIMIT = 0.5
WHEEL_NET_LIMIT = 7.2
MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED, MAX_JOINT_SPEED = 20.0, 50.0, 300.0
TERMINATIONS = ("time_out", "fallen", "diverged", "drifted", "yaw_deviation", "wheel_net")
DR_MASS = (0.8, 1.2)
DR_COM = 0.005
DR_FRICTION = (0.5, 0.8)
GROUND_FRICTION, NOMINAL_FRICTION = 1.0, 0.65
DR_FRICTION_BUCKETS = 32
DR_INIT_ROLL, DR_INIT_ROLL_RATE = (-0.10, 0.10), (-0.25, 0.25)
DR_GYRO_RES, DR_ACCEL_RES = 0.0002, 0.002
# Measured, not assumed: roll_age_ms 0-6 ms (IMU sample -> control start,
# new_balance/LATENCY_MEASUREMENT.md) plus one 200-Hz CAN packet slot. The old
# 1-3 whole steps meant 20-60 ms, up to 10x the hardware latency.
DR_OBS_DELAY_MIN_MS, DR_OBS_DELAY_MAX_MS = 5.0, 20.0

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MJCF = REPO_ROOT / "mujoco_sim2sim/models/trackstand_rl_0916_bike/trackstand_rl_0916.xml"
DEFAULT_CHECKPOINT = (
    REPO_ROOT / "isaaclab_train/logs/rsl_rl/trackstand_rl_v2_rsl/2026-12-02_18-25-59_torque45_b/model_18650.pt"
)


def physics_timing(physics_hz=None):
    """Resolve physics/PD timing without changing the fixed 50-Hz policy clock.

    Require an integer number of physics steps per policy interval rather than
    rounding the requested rate and silently changing elapsed simulation time.
    None retains the default (including existing process-local diagnostics).
    """
    hz = 1.0 / PHYSICS_DT if physics_hz is None else float(physics_hz)
    steps = hz * CONTROL_DT
    sub_ticks = hz / PHYSICS_RATE_MULTIPLE_HZ
    if (not math.isfinite(steps) or sub_ticks < 1
            or not math.isclose(steps, round(steps), rel_tol=0., abs_tol=1e-9)
            or not math.isclose(sub_ticks, round(sub_ticks), rel_tol=0., abs_tol=1e-9)):
        raise ValueError("--physics_hz must be a positive multiple of 200 Hz (for example 800, 1200, 1600)")
    decimation = round(steps)
    return CONTROL_DT / decimation, decimation
