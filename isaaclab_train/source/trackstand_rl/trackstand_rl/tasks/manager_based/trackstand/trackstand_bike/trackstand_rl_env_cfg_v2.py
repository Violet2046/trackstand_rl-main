"""V2: v1 with a rear-wheel velocity action and external integral torque.

Rear Beta action [-1, 1] * 61.6 rad/s -> velocity target held at 50 Hz.
External I integrates velocity error at 200 Hz with Ki=3.3 Nm/rad; IdealPD
computes clip(0.30 * (target_speed - measured_speed) + I, +/-6.28 Nm) at each
1200-Hz physics step. Position Kp=0. Episode reset clears I; target changes retain it.
Passive joint friction remains separate. This models the tested MIT P/host-I
law, not CAN quantization, async feedback or identified firmware dynamics.
Controller gains stay fixed even with DR enabled. Other task settings inherit
v1, including 11 observations, steering, and the remaining DR terms. V2 also
contains invalid pose/joint/PI state and non-finite terminal drift rewards.
Its reward set additionally charges each control step with steering speed above
12 rad/s, discouraging prolonged rapid steering oscillation, and applies bounded
penalties to world-Z angular velocity and to horizontal body speed, so rolling or
orbiting away from spawn costs continuously instead of only at the hard reset.
Its curriculum starts with a loose drift/yaw envelope (1.2 m, 60 deg) and tightens
it to the configured task values, because the full envelope from scratch ends
every episode before the policy can learn to dwell.
"""

from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils.configclass import configclass

from ..mdp.stationary.curriculums import schedule_stationary_envelope
from ..mdp.stationary.numerics import (
    finite_balance_drift_gaussian,
    finite_drift_penalty_quadratic,
    nonfinite_or_extreme_state_v2,
)
from ..mdp.stationary.noise import PerChannelGaussianNoiseCfg
from ..mdp.stationary.observations import balance_imu_state_v2
from ..mdp.stationary.rewards import (
    balance_action_rate_penalty_norm,
    balance_fast_steer_time_penalty,
    balance_heading_penalty_quadratic,
    balance_linear_velocity_penalty,
    balance_roll_shaping,
    balance_survival_reward_binary,
    balance_wheel_slip_penalty,
    balance_yaw_band,
    balance_yaw_rate_penalty,
)
from ..mdp.stationary.velocity_pi import IntegralJointVelocityActionCfg
from .trackstand_rl_env_cfg import TrackstandRLCurriculumsCfg
from ..mdp.stationary.actions import SlewLimitedJointPositionActionCfg
from .trackstand_rl_env_cfg_v1 import (
    TrackstandRLActionsCfgV1,
    TrackstandRLEnvCfgV1,
    TrackstandRLObservationsCfgV1,
    TrackstandRLRewardsCfgV1,
)


# Match v1's rear-wheel speed limit. The individual GIM3510-8 datasheet lists
# 588 output rpm = 61.5752 rad/s, rounded to 61.6 in bicycle_cfg.py.
DRIVE_VELOCITY_SCALE_RAD_S = 61.6
DRIVE_MIT_KD_NM_S_PER_RAD = 0.30
DRIVE_VELOCITY_KI_NM_PER_RAD = 3.3
DRIVE_INTEGRAL_RATE_HZ = 200.0
DRIVE_PI_PHYSICS_RATE_HZ = 1200.0
DRIVE_WHEEL_ANGLE_GAIN_PER_S = 0.0
# 50 ms (2.5 policy steps) kills the measured 24.9 Hz wheel-speed buzz while leaving a
# 1 s trackstand rock untouched.
DRIVE_COMMAND_TAU_S = 0.05
# Human/robot trackstand steering angle: Huang 2012 holds the bar at a fixed 45 deg and
# drives the wheel through it; a rider does the same. 90 deg would let the bike lean on
# a nearly sideways front wheel instead of trackstanding.
STEER_LIMIT_RAD = 0.7854


@configclass
class TrackstandRLActionsCfgV2(TrackstandRLActionsCfgV1):
    """Keep v1 steering; change only the rear action from effort to velocity."""

    # 45 deg, not 90: the human/robot trackstand mechanism is a FIXED ~45 deg steering
    # angle that turns fore-aft motion into lateral correction (Huang 2012 used exactly
    # 45 deg; a real rider holds the bar at ~45 deg). At +-90 deg the solver lets the
    # bike rest against a nearly sideways front wheel instead, and the policy settles
    # into a 76 deg lean-against-it solution with the rear wheel frozen.
    steering = SlewLimitedJointPositionActionCfg(
        asset_name="robot",
        joint_names=["steering_joint"],
        scale=STEER_LIMIT_RAD,
        clip={"steering_joint": (-STEER_LIMIT_RAD, STEER_LIMIT_RAD)},
        max_target_velocity_rad_s=23.9,
    )

    drive = IntegralJointVelocityActionCfg(
        asset_name="robot",
        joint_names=["rear_wheel_joint"],
        scale=DRIVE_VELOCITY_SCALE_RAD_S,
        clip={"rear_wheel_joint": (-DRIVE_VELOCITY_SCALE_RAD_S, DRIVE_VELOCITY_SCALE_RAD_S)},
        use_default_offset=False,
        integral_gain_nm_per_rad=DRIVE_VELOCITY_KI_NM_PER_RAD,
        integral_rate_hz=DRIVE_INTEGRAL_RATE_HZ,
        # First-order lag on the wheel-speed command. Measured on the solved policy:
        # the target flipped sign 29 times/s at a 0.040 s period (24.9 Hz), so it
        # balances by buzzing the wheel at the 50 Hz sampling limit. That is why the
        # MuJoCo replay showed a twitching handlebar and rear wheel, and why the same
        # policy survived only 28.6% of MuJoCo episodes: the buzz is a solver artifact,
        # not a strategy a motor can execute.
        command_lowpass_tau_s=DRIVE_COMMAND_TAU_S,
        # Outer position servo on the encoder's accumulated wheel angle. The inner
        # velocity loop cannot stop the policy's steady "roll a little to stay
        # upright" bias, which integrates into the 0.05 m/s walk to the drift reset.
        wheel_angle_gain_per_s=DRIVE_WHEEL_ANGLE_GAIN_PER_S,
    )


@configclass
class TrackstandRLObservationsCfgV2(TrackstandRLObservationsCfgV1):
    """v2 adds body-frame linear velocity, so translation stops being a hidden state."""

    imu = ObservationTermCfg(
        func=balance_imu_state_v2,
        params={"steer_joint_name": "steering_joint", "drive_joint_name": "rear_wheel_joint"},
        noise=PerChannelGaussianNoiseCfg(
            std=(0.001, 0.001, 0.0012, 0.0012, 0.0012, 0.0, 0.0, 0.0, 0.0,
                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ),
    )


@configclass
class TrackstandRLRewardsCfgV2(TrackstandRLRewardsCfgV1):
    """V2-only shaping that makes holding position out-earn merely staying upright.

    Survival pays a flat 0.1 per step, so without weight here a policy that rolls
    away and dies at the drift/yaw reset loses almost nothing. The quadratic
    displacement penalty keeps a gradient all the way to that reset (0.10/step at
    the 0.5 m boundary), and the yaw-rate and horizontal-speed costs each reach
    0.04 and 0.10 per step, while centimetre-per-second trackstand micro-motion
    stays nearly free.
    """

    fast_steer_time_penalty = RewardTermCfg(
        func=balance_fast_steer_time_penalty,
        weight=0.1,
        params={"speed_threshold": 12.0},
    )
    # A deterministic rollout of the inherited policy balances almost perfectly
    # (0.86 deg roll RMS with DR off) but every single episode ends on the heading
    # cap: it turns at a steady ~3 deg/s and never corrects. Heading, not balance,
    # is the binding failure, so v2 charges yaw rate and rewards holding the spawn
    # heading; the legacy survival/drift weights stay as in v1.
    survival = RewardTermCfg(func=balance_survival_reward_binary, weight=5.0)
    # Dense uprightness gradient. Survival pays a 3-deg lean and a 29-deg lean the
    # same, so the oscillatory rock that a trackstand needs only ever grows until
    # it crosses the fall cliff -- no term ever pays for shrinking it. The 8-deg
    # kernel is wide enough to leave the few-degree rock nearly free (0.98 at 3 deg)
    # and only bites as the amplitude builds (0.53 at 12 deg, 0.13 at 25 deg).
    upright = RewardTermCfg(func=balance_roll_shaping, weight=2.0, params={"sigma": 0.1396})
    # Measured on the best 15-channel policy (MuJoCo trace, FFT): the rear-wheel
    # command flips sign 33 times/s at a 0.043 s period, i.e. it balances by
    # chattering at the 50 Hz sampling limit instead of rocking at the 0.5-1 Hz a
    # trackstand needs. The inherited term cannot see that: it divides the drive
    # delta by 6.28 while the v2 drive action spans 61.6 rad/s, so the chatter cost
    # 1.6e-4 per step. Both channels are normalised actions, so 1.0 is the unit.
    rate_penalty = RewardTermCfg(
        func=balance_action_rate_penalty_norm,
        weight=2.0,
        params={"action_scales": (1.0, 1.0)},
    )
    drift_gauss = RewardTermCfg(
        func=finite_balance_drift_gaussian,
        weight=2.0,
        params={"sigma": 0.25},
    )
    yaw_band = RewardTermCfg(func=balance_yaw_band, weight=5.0, params={"band": 0.1})
    # The band's linear tail is far too weak where the failure happens: see
    # balance_heading_penalty_quadratic. Full weight at the 30 deg reset. A weight of
    # 10 was tried with the 45 deg bar and made the MuJoCo replay WORSE (73/83% ->
    # 58/63%): the bar, not the reward, is what limits heading authority there.
    heading_penalty = RewardTermCfg(
        func=balance_heading_penalty_quadratic, weight=5.0, params={"limit_angle": 0.5236}
    )
    # Measured on the solved policy: 42 Hz wheel-target alternation, traction broken
    # 16-18% of the time with up to 0.62 m/s of slip while the frame moved at
    # 0.014 m/s. A human trackstand rolls, it does not spin. Rolling contact costs
    # nothing here, so the fore-aft rock stays free.
    wheel_slip = RewardTermCfg(
        func=balance_wheel_slip_penalty, weight=5.0, params={"wheel_radius_m": 0.1028, "speed_limit": 0.10}
    )
    yaw_rate_penalty = RewardTermCfg(func=balance_yaw_rate_penalty, weight=2.0)
    linear_velocity_penalty = RewardTermCfg(func=balance_linear_velocity_penalty, weight=5.0)
    displacement_penalty = RewardTermCfg(
        func=finite_drift_penalty_quadratic,
        weight=5.0,
        params={"max_dist": 0.5},
    )


@configclass
class TrackstandRLCurriculumsCfgV2(TrackstandRLCurriculumsCfg):
    """V2-only: begin with a loose drift/yaw envelope and TIGHTEN it to the task values."""

    stationary_envelope = CurriculumTermCfg(func=schedule_stationary_envelope)


@configclass
class TrackstandRLEnvCfgV2(TrackstandRLEnvCfgV1):
    """V1 plant/task with a torque-limited rear PI velocity servo."""

    actions = TrackstandRLActionsCfgV2()
    observations = {"policy": TrackstandRLObservationsCfgV2()}
    rewards = TrackstandRLRewardsCfgV2()
    curriculum = TrackstandRLCurriculumsCfgV2()

    def set_domain_randomization(self, enabled: bool) -> None:
        """Keep v1's other DR terms, but never randomize v2 controller gains."""
        super().set_domain_randomization(enabled)
        # Apply after the parent switch, which restores this event on --dr.
        # Covers construction and repeated pre-construction CLI/config switches.
        self.events.randomize_actuator_gains = None

    def __post_init__(self):
        super().__post_init__()
        # The unloaded P=0.30 loop is numerically unstable at the inherited
        # 400 Hz. A 1200-Hz step passes the measured-inertia/DR live probe;
        # policy/steering target updates remain 50 Hz and external I 200 Hz.
        policy_dt = self.sim.dt * self.decimation
        self.sim.dt = 1.0 / DRIVE_PI_PHYSICS_RATE_HZ
        self.decimation = round(policy_dt / self.sim.dt)
        self.sim.render_interval = self.decimation
        # Retain all v1 torque/speed limits and separately configured passive losses.
        # IdealPD clips AFTER Kd * velocity error. Its native PhysX PD stays zero.
        self.scene.robot.actuators["drive"] = self.scene.robot.actuators["drive"].replace(
            stiffness=0.0,
            damping=DRIVE_MIT_KD_NM_S_PER_RAD,
        )
        # V2-only containment: pose/joint/PI NaNs must reset, and a dying env's
        # invalid position must not poison rewards before that reset occurs.
        self.terminations.diverged.func = nonfinite_or_extreme_state_v2
        self.rewards.drift_gauss.func = finite_balance_drift_gaussian
