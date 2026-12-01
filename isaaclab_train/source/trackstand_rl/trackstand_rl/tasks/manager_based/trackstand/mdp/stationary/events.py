import math
from typing import Optional

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from ..events import randomize_ground_plane_material
from .env_ids import normalize_env_ids

__all__ = [
    "randomize_ground_plane_material",
    "randomize_initial_roll",
    "reset_observation_latency",
    "reset_imu_turnon_residuals",
]


def randomize_initial_roll(
    env: ManagerBasedRLEnv,
    env_ids: Optional[torch.Tensor],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    roll_range: tuple[float, float] = (-0.1, 0.1),
):
    """Apply a small random roll perturbation to the root state on reset."""
    import isaaclab.utils.math as math_utils

    asset = env.scene[asset_cfg.name]

    env_ids = normalize_env_ids(env, env_ids)
    num = len(env_ids)

    roll = math_utils.sample_uniform(
        roll_range[0], roll_range[1], (num,), device=env.device
    )

    # Isaac Sim uses (x, y, z, w) quaternion order.
    # Pure roll rotation around X: x = sin(roll/2), y=0, z=0, w = cos(roll/2)
    half_roll = roll * 0.5
    quat = torch.zeros(num, 4, device=env.device)
    quat[:, 0] = torch.sin(half_roll)  # x
    quat[:, 3] = torch.cos(half_roll)  # w

    asset.write_root_pose_to_sim(
        torch.cat(
            [
                asset.data.root_pos_w[env_ids, :3],  # keep position
                quat,
            ],
            dim=-1,
        ),
        env_ids=env_ids,
    )


def reset_imu_turnon_residuals(
    env: ManagerBasedRLEnv,
    env_ids: Optional[torch.Tensor],
    gyro_res_bias_std: float = 0.03,   # rad/s: per-episode gyro turn-on bias RESIDUAL (post-calibration)
    accel_res_bias_std: float = 0.02,  # per-episode ACCELEROMETER turn-on residual on the gravity channels, ~1 deg
):
    """Resample the per-episode IMU sensor model read by ``balance_imu_state``.

    Models what remains AFTER calibration: the turn-on/initial bias residual
    (the spread of per-boot mean offsets the firmware's calibration leaves
    behind). The stds should be set to the MEASURED post-calibration residual
    spread, not the raw uncalibrated bias.

    Writes buffers onto ``env`` (created lazily on first call):
      - ``_imu_tilt_bias`` (n, 2): constant offset on [gravity_y, gravity_z]
      - ``_imu_gyro_bias`` (n, 3): constant offset on body angular velocity

    Biases are per-episode *constants* (the observation term's GaussianNoiseCfg
    adds white noise on top).
    """
    num = env.num_envs
    device = env.device
    if not hasattr(env, "_imu_gyro_bias"):
        env._imu_gyro_bias = torch.zeros(num, 3, device=device)
        env._imu_tilt_bias = torch.zeros(num, 2, device=device)

    env_ids = normalize_env_ids(env, env_ids)
    n = len(env_ids)

    env._imu_gyro_bias[env_ids] = torch.randn(n, 3, device=device) * gyro_res_bias_std
    env._imu_tilt_bias[env_ids] = torch.randn(n, 2, device=device) * accel_res_bias_std


def reset_observation_latency(
    env: ManagerBasedRLEnv,
    env_ids: Optional[torch.Tensor],
    min_delay_ms: float = 5.0,
    max_delay_ms: float = 20.0,
):
    """Sample a per-episode observation latency in MILLISECONDS and prime its buffer.

    The hardware budget is measured, not assumed: the ROS2 probe reports
    ``roll_age_ms`` 0-6 ms from IMU sample to control start
    (``new_balance/LATENCY_MEASUREMENT.md``), and the CAN command round trip adds a
    packet slot at 200 Hz. The previous 1-3 whole steps modelled 20-60 ms, i.e. up
    to 10x the measured latency, which handicapped the policy far more than the bike
    does. Milliseconds are converted to whole steps plus a fractional weight so a
    12 ms delay is not rounded to either 0 or 20 ms.
    """
    if min_delay_ms < 0.0 or max_delay_ms < min_delay_ms:
        raise ValueError("Observation delay must satisfy 0 <= min_delay_ms <= max_delay_ms.")

    step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
    max_delay_steps = int(math.floor(max_delay_ms / 1000.0 / step_dt + 1e-9))

    env_ids = normalize_env_ids(env, env_ids)
    if not hasattr(env, "_obs_delay"):
        env._obs_max_delay = max_delay_steps
        env._obs_delay = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._obs_delay_frac = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        env._obs_needs_prime = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        env._obs_buffer = None
    elif env._obs_max_delay != max_delay_steps:
        raise ValueError("Observation delay max must remain constant after buffer creation.")

    delay_ms = torch.rand(len(env_ids), device=env.device, dtype=torch.float32) * (max_delay_ms - min_delay_ms)
    delay_ms = delay_ms + min_delay_ms
    steps = delay_ms / (1000.0 * step_dt)
    whole = torch.floor(steps)
    env._obs_delay[env_ids] = whole.long()
    env._obs_delay_frac[env_ids] = steps - whole
    env._obs_needs_prime[env_ids] = True
