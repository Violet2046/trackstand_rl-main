"""Float32 controller arithmetic sensitivity, with unchanged float64 MuJoCo.

Targets and PI/PD temporaries round at source-equivalent float32 operation
boundaries. Physics state, integration, model arrays and observation/reward/
termination code remain native. This does not match all PhysX/GPU precision.
"""

from contextlib import contextmanager
from functools import wraps
import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np

from newbike_mujoco_v2 import contract as c


ROOT = Path(__file__).resolve().parents[3]
SOURCE_SHA256 = {
    "mujoco_sim2sim/src/newbike_mujoco_v2/env.py": "3cbbd6d33496026e4f29e7895a0151a5dec551d92525683653b6b21071533b12",
    "mujoco_sim2sim/src/newbike_mujoco_v2/control.py": "6e3affa1e2865a4d886751593515810d51eeea10dd4f681d4cdffd493bfb6a5c",
    "isaaclab_train/source/trackstand_rl/trackstand_rl/tasks/manager_based/trackstand/mdp/stationary/actions.py":
        "d27d662058f6e0d8d240db04b884ef932ef5d7d82ae3ad63d36270f987d879f9",
    "isaaclab_train/source/trackstand_rl/trackstand_rl/tasks/manager_based/trackstand/mdp/stationary/velocity_pi.py":
        "695890403bc4a483297782f6b84f535d69a1af5e49e5ddb76c2542a5aac3a1e6",
}
PROFILES = {
    "baseline": {"intervention": "unchanged native v2"},
    "controller_float32": {
        "intervention": "float32 held targets, PI/PD arithmetic, controller state reads and integral memory only",
        "policy_target_hz": 50, "integral_hz": 200, "pd_physics_hz": 1200,
        "physics_state_model": "native float64; no qpos/qvel rounding or model changes",
        "physical_actuator_force_limits": "native float64 actuator force ranges retained",
        "scope": "arithmetic sensitivity; not full PhysX/GPU precision matching",
    },
}
F32 = np.float32


def target_update(action, held_steering):
    action = np.asarray(action, dtype=np.float32)
    desired = np.clip(action[0] * F32(c.STEER_SCALE), -F32(c.STEER_POSITION_LIMIT), F32(c.STEER_POSITION_LIMIT))
    # Isaac precomputes this Python scalar then Torch casts the clamp bound.
    max_step = F32(c.STEER_SLEW_RATE * c.CONTROL_DT)
    delta = np.clip(desired - F32(held_steering), -max_step, max_step)
    steering = F32(held_steering) + delta
    drive = np.clip(action[1] * F32(c.DRIVE_SCALE), -F32(c.DRIVE_SPEED_LIMIT), F32(c.DRIVE_SPEED_LIMIT))
    return F32(steering), F32(drive)


class Float32VelocityIntegral:
    """Native trapezoidal I and anti-windup, rounding each arithmetic operation."""

    def __init__(self, gain_nm_per_rad):
        if not math.isfinite(gain_nm_per_rad) or gain_nm_per_rad < 0:
            raise ValueError("Integral gain must be finite and nonnegative")
        self.gain_nm_per_rad = F32(gain_nm_per_rad)
        self.reset()

    def reset(self):
        self.error_rad = self.torque_nm = self.previous_error = F32(0.)
        self.initialized = False
        self.limited_updates = 0

    def update(self, error, dt, proportional_gain, effort_limit):
        if self.gain_nm_per_rad == F32(0.):
            return self.torque_nm
        error, dt, proportional_gain, effort_limit = map(F32, (error, dt, proportional_gain, effort_limit))
        increment = F32(.5) * (error + self.previous_error) * dt if self.initialized else F32(0.)
        proposed = self.gain_nm_per_rad * (self.error_rad + increment)
        candidate = np.clip(proposed, -effort_limit, effort_limit)
        delta = candidate - self.torque_nm
        total = proportional_gain * error + candidate
        if (total > effort_limit and delta > F32(0.)) or (total < -effort_limit and delta < F32(0.)):
            candidate = self.torque_nm
        self.limited_updates += int(candidate != proposed)
        self.torque_nm = F32(candidate)
        self.error_rad = F32(candidate / self.gain_nm_per_rad)
        self.previous_error = F32(error)
        self.initialized = True
        return self.torque_nm


def controller_torques(steering_target, steering_position, steering_velocity, drive_error, integral_torque, kp, kd, limits):
    steering_error = F32(steering_target) - F32(steering_position)
    steering = F32(kp[0]) * steering_error - F32(kd[0]) * F32(steering_velocity)
    drive = F32(kd[1]) * F32(drive_error) + F32(integral_torque)
    computed = np.asarray([steering, drive], dtype=np.float32)
    limits = np.asarray(limits, dtype=np.float32)
    return computed, np.clip(computed, -limits, limits)


def float32_step(self, action, observe_terminal=True):
    """Native step with only target/error/integral/torque arithmetic substituted.

    Non-controller bookkeeping and physics calls below mirror the source-hashed
    native method, including wheel counter, projection and observation timing.
    """
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("Expected two finite normalized policy actions")
    self._prev_action[:], self.raw_action[:] = self.raw_action, action
    self._steer_cmd, self._drive_cmd = target_update(action, self._steer_cmd)
    d, m = self.data, self.model
    for sub in range(self.decimation):
        error = F32(self._drive_cmd) - F32(d.qvel[self._rear_dof])
        if self._physics_steps % self.integral_decimation == 0:
            self.integral.update(error, self.integral_dt, self.kd[1], self._limits[1])
        self._physics_steps += 1
        computed, applied = controller_torques(
            self._steer_cmd, d.qpos[self._steer_qadr], d.qvel[self._steer_dof],
            error, self.integral.torque_nm, self.kp, self.kd, self._limits,
        )
        self.computed_torque[:], self.applied_torque[:] = computed, applied
        if not self.motors_enabled:
            self.applied_torque[:] = 0.
        d.ctrl[self._acts] = self.applied_torque
        self.physics_computed_torques[sub] = self.computed_torque
        self.physics_drive_velocity_rad_s[sub] = d.qvel[self._rear_dof]
        self.physics_drive_error_rad_s[sub] = error
        mujoco.mj_step(m, d)
        self.physics_torques[sub] = d.actuator_force[self._acts]
        self.physics_drive_integral_nm[sub] = self.integral.torque_nm
        rear_position = float(d.qpos[self._rear_qadr])
        self.wheel_net_angle += rear_position - self._previous_rear_position
        self._previous_rear_position = rear_position
        if self.lock_steer:
            d.qpos[self._steer_qadr], d.qvel[self._steer_dof] = 0., 0.
        if self.velocity_limit_mode == "project":
            d.qvel[self._dofs] = np.clip(d.qvel[self._dofs],
                                        [-c.STEER_SPEED_LIMIT, -c.DRIVE_SPEED_LIMIT],
                                        [c.STEER_SPEED_LIMIT, c.DRIVE_SPEED_LIMIT])
    mujoco.mj_forward(m, d)
    self._step += 1
    self._done = self._check_terminations()
    self._compute_reward()
    observation = self.observe() if observe_terminal or not self._done else np.zeros(11, dtype=np.float32)
    return observation, self._done


@contextmanager
def patched_v2_environment(profile="controller_float32"):
    """Same isolated analyst API; baseline uses the original step without wrapping.

    Treatment replaces the class step in this context. Analyst warning/state
    observers must wrap BikeBalanceEnv.step AFTER entering this context so they
    observe the selected implementation. All three class methods are restored.
    """
    from newbike_mujoco_v2.env import BikeBalanceEnv

    if profile not in PROFILES:
        raise ValueError(f"Unknown precision profile {profile!r}")
    for relative, expected in SOURCE_SHA256.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Precision candidate native source changed: {relative}")
    original_init, original_reset, original_step = BikeBalanceEnv.__init__, BikeBalanceEnv.reset, BikeBalanceEnv.step
    configurations = []

    @wraps(original_init)
    def init(env, *args, **kwargs):
        original_init(env, *args, **kwargs)
        if not np.isclose(env.physics_dt, 1 / 1200, rtol=0, atol=1e-15):
            raise ValueError("Precision comparison requires unchanged 1200-Hz physics/PD")
        if profile == "controller_float32":
            env.integral = Float32VelocityIntegral(c.DRIVE_INTEGRAL_GAIN)
            env._steer_cmd, env._drive_cmd = F32(env._steer_cmd), F32(env._drive_cmd)
        configurations.append(dict(
            env_index=len(configurations), profile=profile, declared_intervention=PROFILES[profile].copy(),
            controller_arithmetic="float32" if profile != "baseline" else "native",
            physics_qpos_dtype=str(env.data.qpos.dtype), physics_qvel_dtype=str(env.data.qvel.dtype),
            integral_gain_nominal_nm_per_rad=c.DRIVE_INTEGRAL_GAIN,
            integral_gain_used_nm_per_rad=float(env.integral.gain_nm_per_rad),
            clocks=dict(physics_dt_s=env.physics_dt, integral_dt_s=env.integral_dt, policy_dt_s=env.CTRL_DT),
        ))

    @wraps(original_reset)
    def reset(env):
        observations = original_reset(env)
        if profile == "controller_float32":
            env._steer_cmd, env._drive_cmd = F32(env._steer_cmd), F32(env._drive_cmd)
        return observations

    BikeBalanceEnv.__init__, BikeBalanceEnv.reset = init, reset
    if profile == "controller_float32":
        BikeBalanceEnv.step = float32_step
    try:
        yield configurations
    finally:
        BikeBalanceEnv.__init__, BikeBalanceEnv.reset, BikeBalanceEnv.step = original_init, original_reset, original_step
