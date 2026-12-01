"""V2 with physics-rate wheel-net tracking before policy-rate terminations."""

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

from ..mdp.stationary.wheel_net import WheelNetAngleTracker
from .trackstand_rl_env import TrackstandRLEnvV1


class TrackstandRLEnvV2(TrackstandRLEnvV1):
    """Track actual rear rotation without v1's delayed endpoint-speed integral."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._wheel_net_callback_handle = None
        self._wheel_net_tracker = None
        super().__init__(cfg, render_mode, **kwargs)
        from isaaclab_physx.physics.physx_manager import IsaacEvents

        self._wheel_net_tracker = WheelNetAngleTracker(self._drive_position())
        self.wheel_net_angle = self._wheel_net_tracker.angle_rad
        # Spawn-relative heading, integrated from the gyro at PHYSICS rate. The policy
        # cannot measure absolute heading; integrating the yaw rate once per 20 ms
        # policy step aliases the rate the balanced policy reverses every step and the
        # estimate random-walks up to 25 deg away from the truth over 30 s.
        self._heading_est = torch.zeros(self.num_envs, device=self.device)
        self._wheel_net_callback_handle = self.sim.physics_manager.register_callback(
            self._update_wheel_net,
            event=IsaacEvents.POST_PHYSICS_STEP,
            name="trackstand_v2_wheel_net",
        )

    def _drive_position(self):
        # The post-physics callback precedes scene.update(): bypass lazy caches.
        position = self.scene["robot"].root_view.get_dof_positions()
        position = position if isinstance(position, torch.Tensor) else wp.to_torch(position)
        return position[:, self._drive_idx]

    def _integrate_heading(self, physics_dt: float) -> None:
        """psi_dot = (q sin(roll) + r cos(roll)) / cos(pitch) on the measured rates."""
        data = self.scene["robot"].data
        quat = data.root_quat_w.torch
        ang_vel_b = math_utils.quat_apply_inverse(quat, data.root_link_ang_vel_w.torch)
        if hasattr(self, "_imu_gyro_bias"):
            ang_vel_b = ang_vel_b + self._imu_gyro_bias
        roll, pitch, _ = math_utils.euler_xyz_from_quat(quat)
        cos_pitch = torch.cos(pitch).clamp(min=0.2)
        yaw_rate = (ang_vel_b[:, 1] * torch.sin(roll) + ang_vel_b[:, 2] * torch.cos(roll)) / cos_pitch
        self._heading_est = self._heading_est + yaw_rate * physics_dt

    def _update_wheel_net(self, _physics_dt):
        self._wheel_net_tracker.update(self._drive_position())
        self._integrate_heading(float(_physics_dt))

    def step(self, action):
        # Each physics callback updates wheel_net_angle before the manager checks
        # terminations. Skip the inherited post-step speed integral entirely.
        return ManagerBasedRLEnv.step(self, action)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self._wheel_net_tracker is not None:
            self._wheel_net_tracker.reset(self._drive_position(), env_ids)
            self.spawn_yaw[env_ids] = self._heading_of()[env_ids]
            self._heading_est[env_ids] = 0.0

    def reset(self, seed=None, env_ids=None, options=None):
        # _reset_idx handles full, partial, failure and timeout resets alike.
        return ManagerBasedRLEnv.reset(self, seed=seed, env_ids=env_ids, options=options)

    def close(self):
        handle = getattr(self, "_wheel_net_callback_handle", None)
        if handle is not None:
            handle.deregister()
            self._wheel_net_callback_handle = None
        super().close()
