import math

import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


def _apply_obs_latency(env: ManagerBasedRLEnv, obs: torch.Tensor) -> torch.Tensor:
    """Return a per-env delayed copy of ``obs`` via a ring buffer on ``env``.

    Delay is ``env._obs_delay`` whole steps plus ``env._obs_delay_frac`` of the next
    step (both set by ``reset_observation_latency``); index 0 of the buffer is the
    newest sample, so buffer[d] is ``d`` steps old. The fractional part matters at
    50 Hz: the measured hardware latency (``roll_age_ms`` 0-6 ms plus the CAN round
    trip) is 5-20 ms, which is 12-100 % of one 20 ms policy step, so a whole-step
    delay can only round it to 0 or 20 ms.
    Freshly reset envs are primed with the current obs so they never read stale
    history from the previous episode.
    """
    n_env, obs_dim = obs.shape
    buf_len = env._obs_max_delay + 2
    if getattr(env, "_obs_buffer", None) is None or env._obs_buffer.shape != (buf_len, n_env, obs_dim):
        env._obs_buffer = obs.unsqueeze(0).expand(buf_len, n_env, obs_dim).clone()

    env._obs_buffer = torch.roll(env._obs_buffer, shifts=1, dims=0)
    env._obs_buffer[0] = obs

    # prime just-reset envs so buffer[d] is a valid (not stale) sample
    prime = getattr(env, "_obs_needs_prime", None)
    if prime is not None and bool(prime.any()):
        env._obs_buffer[:, prime] = obs[prime].unsqueeze(0)
        env._obs_needs_prime[prime] = False

    delay = env._obs_delay.clamp(0, buf_len - 2)
    frac = getattr(env, "_obs_delay_frac", None)
    newer = torch.gather(env._obs_buffer, 0, delay.view(1, n_env, 1).expand(1, n_env, obs_dim)).squeeze(0)
    if frac is None or not bool(frac.any()):
        return newer
    older = torch.gather(env._obs_buffer, 0, (delay + 1).view(1, n_env, 1).expand(1, n_env, obs_dim)).squeeze(0)
    return newer + frac.clamp(0.0, 1.0).unsqueeze(-1) * (older - newer)


def _accumulate_motor_speeds(env: ManagerBasedRLEnv, steer_v: torch.Tensor, drive_v: torch.Tensor) -> None:
    """Sum / max the |motor speeds| per env for later terminal logging.

    Called every step from balance_imu_state; consumed and reset per episode by
    ``mdp.stationary.curriculums.log_motor_speeds``. Pure diagnostics — no effect
    on the policy, reward, or dynamics.
    """
    if not hasattr(env, "_motor_speed_count"):
        z = torch.zeros(env.num_envs, device=env.device)
        env._drive_speed_sum = z.clone()
        env._drive_speed_max = z.clone()
        env._steer_speed_sum = z.clone()
        env._steer_speed_max = z.clone()
        env._motor_speed_count = z.clone()
    dv, sv = drive_v.abs(), steer_v.abs()
    env._drive_speed_sum += dv
    env._steer_speed_sum += sv
    env._drive_speed_max = torch.maximum(env._drive_speed_max, dv)
    env._steer_speed_max = torch.maximum(env._steer_speed_max, sv)
    env._motor_speed_count += 1.0


def balance_imu_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    steer_joint_name: str = "Revolute_9",
    drive_joint_name: str = "Revolute_8",
    obs_clip: float = 100.0,
) -> torch.Tensor:
    """IMU-rich observation for stationary balancing.

    Returns (num_envs, 13):
        [gravity_y, gravity_z,           # projected gravity (roll-lean, upright)
         ang_vel_x, ang_vel_y, ang_vel_z, # body-frame angular velocity
         lin_vel_x, lin_vel_y,           # body-frame linear velocity (drift)
         steering_pos, drive_pos,        # joint positions
         steering_vel, drive_vel,        # joint velocities
         sin_steer, cos_steer]           # encoded steering angle
    (The four joint channels are currently UN-commented for the 13-dim x noise
     2x2 experiment (09090950). Re-comment them to restore the 9-dim obs that
     2242/2246/2248/09090944 trained with — remember to shorten the noise tuple
     to 9 entries at the same time.)
    """
    asset = env.scene[asset_cfg.name]

    # Derive gravity/velocities from the RAW root quaternion instead of the
    # kernel-cached derived fields. The raw pose buffer is updated synchronously
    # by the reset-write kernels, but _reset_pose() does NOT invalidate the
    # projected_gravity_b / *_b caches (audit finding) — so in the post-reset
    # window those return the dying pose's values, and the FIRST observation of
    # a new episode would feed the policy stale gravity for one step.
    q = asset.data.root_quat_w.torch  # (N, 4) xyzw, raw buffer — fresh in all windows
    g_vec = torch.zeros(q.shape[0], 3, device=env.device)
    g_vec[:, 2] = -1.0  # normalized gravity direction in world frame
    g_b = math_utils.quat_apply_inverse(q, g_vec)
    gravity_y = g_b[:, 1:2]  # roll lean
    gravity_z = g_b[:, 2:3]  # upright

    ang_vel = math_utils.quat_apply_inverse(q, asset.data.root_link_ang_vel_w.torch)
    lin_vel_xy = math_utils.quat_apply_inverse(q, asset.data.root_link_lin_vel_w.torch)[:, :2]

    steer_idx = asset.find_joints(steer_joint_name)[0][0]
    drive_idx = asset.find_joints(drive_joint_name)[0][0]

    steer_pos = asset.data.joint_pos[:, steer_idx : steer_idx + 1]
    drive_pos = asset.data.joint_pos[:, drive_idx : drive_idx + 1]
    steer_vel = asset.data.joint_vel[:, steer_idx : steer_idx + 1]
    drive_vel = asset.data.joint_vel[:, drive_idx : drive_idx + 1]

    # diagnostics: accumulate TRUE motor speeds each step for per-episode
    # terminal logging (read + reset at reset by curriculums.log_motor_speeds)
    _accumulate_motor_speeds(env, steer_vel[:, 0], drive_vel[:, 0])

    sin_steer = torch.sin(steer_pos)
    cos_steer = torch.cos(steer_pos)

    obs = torch.cat(
        [
            gravity_y, gravity_z,
            ang_vel,
            lin_vel_xy,
            steer_pos, drive_pos,
            steer_vel, drive_vel,
            sin_steer, cos_steer,
        ],
        dim=-1,
    )

    # --- IMU sensor-model domain randomization (per-episode, set by
    #     mdp.stationary.events.reset_imu_turnon_residuals) ---
    if hasattr(env, "_imu_tilt_bias"):
        obs[:, 0:2] = obs[:, 0:2] + env._imu_tilt_bias   # [gravity_y, gravity_z] accel/mount bias
        obs[:, 2:5] = obs[:, 2:5] + env._imu_gyro_bias   # body angular velocity gyro bias
    if hasattr(env, "_obs_delay"):
        obs = _apply_obs_latency(env, obs)

    # Last line of defence: a stray non-finite value from one diverging env must
    # never reach the shared network, or the PPO update NaNs every policy weight.
    # The clamp covers the *finite but huge* case, which killed the torque runs: an
    # unbounded rear wheel put |drive_vel| = 2420 rad/s in this vector, and with
    # obs_normalization=False that single feature drove the critic's value loss to
    # 1e4 -> NaN -> NaN policy weights. Every real signal here is well inside +-obs_clip
    # (gravity <= 1, motor speeds <= ~60 rad/s), so this only ever bites an env that is
    # already diverging (and which the `diverged` termination resets the same step).
    obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(obs, -obs_clip, obs_clip)


# The drift the policy must reject is centimetres per second, while gravity and gyro
# channels are O(1); feeding the raw values leaves the new inputs invisible to the
# first Linear layer, so they are scaled into a comparable range.
LINEAR_VELOCITY_SCALE = 20.0
# Spawn-relative displacement is dead-reckoned on the real bike (encoder + IMU);
# scaling it keeps the 0.5 m task boundary at a comparable magnitude.
DISPLACEMENT_SCALE = 10.0

# The bike has no velocity sensor and no position sensor. The deployed v3 policy
# estimates the body-frame velocity from the rear-wheel encoder (rolling radius x
# wheel speed, gain-corrected, 50 ms low-pass) and dead-reckons the displacement
# from that velocity and the yaw estimate. v2 is trained on the SAME quantity:
# a policy trained on simulated ground truth learns a velocity loop the hardware
# cannot close (MuJoCo replay: ground-truth observation 78.8% timeout, the
# wheel-odometry estimate 55.9%). Constants match deploy/contracts_v3.py.
WHEEL_ROLLING_RADIUS_M = 0.0707
DEPLOY_VELOCITY_GAIN = 0.88
DEPLOY_VELOCITY_FILTER_TAU_S = 0.05
MAX_ODOMETRY_SPEED_M_S = 1.0
# Per-episode randomisation of the odometry gain (DR only): the effective rolling
# radius, tyre slip and mounting all change the 0.88 measured in the simulator.
ODOMETRY_GAIN_RANGE = (0.65, 1.1)


def _deploy_linear_velocity(env: ManagerBasedRLEnv, ground_truth_b: torch.Tensor) -> torch.Tensor:
    """Body-frame velocity the bike can actually measure (wheel odometry in v2).

    The v2 env maintains the deployed estimator's state; without it (standalone
    observation tests) the simulated ground truth is returned unchanged.
    """
    velocity = getattr(env, "_odometry_velocity_m_s", None)
    if velocity is None:
        return ground_truth_b
    return torch.stack((velocity, torch.zeros_like(velocity)), dim=-1)


def _deploy_displacement(env: ManagerBasedRLEnv, asset) -> torch.Tensor:
    """Spawn-relative displacement the bike can actually estimate (dead reckoning)."""
    offset = getattr(env, "_odometry_offset_m", None)
    if offset is None:
        return asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return offset


def balance_imu_state_v2(    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    steer_joint_name: str = "steering_joint",
    drive_joint_name: str = "rear_wheel_joint",
) -> torch.Tensor:
    """Return (num_envs, 16): body angular velocity, velocity, displacement, heading.

    Order: gravity Y/Z, body angular velocity XYZ, body linear velocity XY scaled by
    ``LINEAR_VELOCITY_SCALE``, spawn-relative displacement XY scaled by
    ``DISPLACEMENT_SCALE``, steering/rear positions (rad), steering/rear velocities
    (rad/s), sin/cos of the steering position, then the spawn-relative heading.

    v1 dropped the linear velocities, which makes translation a HIDDEN state: the
    gravity/gyro/joint observation is identical whether the bike stands still or
    creeps at a constant speed, so a memoryless policy cannot regulate position no
    matter how the reward is shaped. Velocity alone only lets it slow the walk down;
    the accumulating offset needs to be visible for the loop to close, because the
    task bound is on position, not on speed. Heading is the same argument one level
    up: the gyro exposes yaw rate, the task bounds absolute heading at 30 deg, and a
    policy that balances perfectly still turns into that bound (18.2% of episodes).
    """
    return _imu_state(
        env,
        asset_cfg,
        steer_joint_name,
        drive_joint_name,
        include_linear_velocity=True,
        include_displacement=True,
        include_heading=True,
    )


def balance_imu_state_v1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    steer_joint_name: str = "steering_joint",
    drive_joint_name: str = "rear_wheel_joint",
) -> torch.Tensor:
    """Return (num_envs, 11) without body linear-velocity observations.

    Order: gravity Y/Z (dimensionless), body angular velocity XYZ (rad/s),
    steering/rear positions (rad), steering/rear velocities (rad/s), and
    sin/cos of steering position. Joint positions are native simulator values;
    no new wrapping or zero-reference behavior is introduced. Finite values are
    not clipped; NaN and infinity are still replaced with zero.
    """
    return _imu_state(env, asset_cfg, steer_joint_name, drive_joint_name, include_linear_velocity=False)


def _imu_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    steer_joint_name: str,
    drive_joint_name: str,
    include_linear_velocity: bool,
    include_displacement: bool = False,
    include_heading: bool = False,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    # Match v0: use the raw xyzw quaternion so reset observations do not read
    # stale cached projected-gravity or body-frame-velocity fields.
    quat = asset.data.root_quat_w.torch
    gravity_w = torch.zeros(quat.shape[0], 3, device=env.device)
    gravity_w[:, 2] = -1.0
    gravity_b = math_utils.quat_apply_inverse(quat, gravity_w)
    ang_vel_b = math_utils.quat_apply_inverse(quat, asset.data.root_link_ang_vel_w.torch)
    lin_vel_b = math_utils.quat_apply_inverse(quat, asset.data.root_link_lin_vel_w.torch)[:, :2]

    steer_idx = asset.find_joints(steer_joint_name)[0][0]
    drive_idx = asset.find_joints(drive_joint_name)[0][0]
    steer_pos = asset.data.joint_pos[:, steer_idx : steer_idx + 1]
    drive_pos = asset.data.joint_pos[:, drive_idx : drive_idx + 1]
    steer_vel = asset.data.joint_vel[:, steer_idx : steer_idx + 1]
    drive_vel = asset.data.joint_vel[:, drive_idx : drive_idx + 1]
    _accumulate_motor_speeds(env, steer_vel[:, 0], drive_vel[:, 0])

    channels = [gravity_b[:, 1:3], ang_vel_b]
    if include_linear_velocity:
        channels.append(_deploy_linear_velocity(env, lin_vel_b) * LINEAR_VELOCITY_SCALE)
    if include_displacement:
        channels.append(_deploy_displacement(env, asset) * DISPLACEMENT_SCALE)
    channels.extend(
        (
            steer_pos,
            drive_pos,
            steer_vel,
            drive_vel,
            torch.sin(steer_pos),
            torch.cos(steer_pos),
        )
    )
    obs = torch.cat(channels, dim=-1)
    if include_heading:
        # Heading vs the post-reset heading, wrapped to [-pi, pi]. The gyro channel
        # gives yaw RATE only, so without this the heading is a hidden state: the
        # task terminates at 30 deg, and a slow 1 deg/s turn reaches it in 30 s no
        # matter how well the bike balances (measured 18.2% of episodes). The value
        # is the GYRO-INTEGRATED estimate, not ground truth, because that is what the
        # bike can actually measure: no magnetometer is available on this build.
        heading = _integrated_heading(env, ang_vel_b, quat)
        obs = torch.cat((obs, heading.unsqueeze(-1)), dim=-1)
    # Same per-episode IMU residuals, applied to the same first five channels.
    if hasattr(env, "_imu_tilt_bias"):
        obs[:, 0:2] += env._imu_tilt_bias
        obs[:, 2:5] += env._imu_gyro_bias

    obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    if hasattr(env, "_obs_delay"):
        obs = _apply_obs_latency(env, obs)
    return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)


def step_heading_estimate(
    estimate: torch.Tensor,
    quat: torch.Tensor,
    ang_vel_b: torch.Tensor,
    dt: float,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """One physics step of the gyro heading integral.

    psi_dot = (q sin(roll) + r cos(roll)) / cos(pitch) for a ZYX attitude. Taking the
    world-Z component of omega instead leaves a roll/pitch coupling bias, and only
    integrating once per 20 ms policy step aliases a rate that reverses every step.
    """
    measured = ang_vel_b if bias is None else ang_vel_b + bias
    roll, pitch, _ = math_utils.euler_xyz_from_quat(quat)
    cos_pitch = torch.cos(pitch).clamp(min=0.2)
    yaw_rate = (measured[:, 1] * torch.sin(roll) + measured[:, 2] * torch.cos(roll)) / cos_pitch
    return estimate + yaw_rate * dt


def _integrated_heading(env: ManagerBasedRLEnv, ang_vel_b: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Return the spawn-relative heading the bike could actually measure.

    Hardware has no absolute heading sensor, so the policy input is the integral of
    the measured yaw rate. ``TrackstandRLEnvV2`` accumulates that integral at PHYSICS
    rate inside its post-physics callback: integrating once per 20 ms policy step
    aliases the yaw rate that a balanced policy reverses every step, and the estimate
    then random-walks (measured 5-25 deg of error in 30 s), so the policy regulated a
    heading it could not see. This reader only wraps the maintained estimate; the
    fallback keeps standalone observation tests working without the env class.
    """
    estimate = getattr(env, "_heading_est", None)
    if estimate is None:
        step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
        bias = env._imu_gyro_bias if hasattr(env, "_imu_gyro_bias") else None
        estimate = step_heading_estimate(torch.zeros(ang_vel_b.shape[0], device=ang_vel_b.device),
                                        quat, ang_vel_b, step_dt, bias)
    return torch.remainder(estimate + math.pi, 2.0 * math.pi) - math.pi


def balance_command_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Provide the current velocity command to the policy.

    Returns (num_envs, 1): [target_vel_x]
    """
    vel_cmd = env.command_manager.get_command("velocity")
    return vel_cmd[:, 0].unsqueeze(-1)
