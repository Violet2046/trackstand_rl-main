"""V2: v1 with a rear-wheel TORQUE action and a 16-channel observation.

Rear Beta action [-1, 1] * 6.28 N m, written straight to the joint every 50-Hz
step. The IdealPD that carries it has zero stiffness and zero damping, so the
channel is a pure torque source: the retired 200-Hz velocity PI rejected exactly
the micro-forces a trackstand is built from (Wang 2024), and any rear damping
would silently rebuild it. Passive joint friction remains separate, and the
driven motor's own +/-6.28 N m clamp is the only effort limit. Controller gains
stay fixed even with DR enabled. Other task settings inherit v1, including
steering and the remaining DR terms. V2 also contains invalid pose/joint/action
state and non-finite terminal drift rewards.
Its reward set additionally charges each control step with steering speed above
12 rad/s, discouraging prolonged rapid steering oscillation, and applies bounded
penalties to world-Z angular velocity and to horizontal body speed, so rolling or
orbiting away from spawn costs continuously instead of only at the hard reset.
Its curriculum starts with a loose drift/yaw envelope (1.2 m, 60 deg) and tightens
it to the configured task values, because the full envelope from scratch ends
every episode before the policy can learn to dwell.
"""

from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.envs.mdp.actions import JointEffortActionCfg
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
    balance_wheel_net_angle_penalty,
    balance_wheel_slip_penalty,
    balance_yaw_band,
    balance_yaw_rate_penalty,
)
from .trackstand_rl_env_cfg import TrackstandRLCurriculumsCfg
from ..mdp.stationary.actions import SlewLimitedJointPositionActionCfg
from .trackstand_rl_env_cfg_v1 import (
    TrackstandRLActionsCfgV1,
    TrackstandRLEnvCfgV1,
    TrackstandRLObservationsCfgV1,
    TrackstandRLRewardsCfgV1,
)


# The drive actuator keeps v1's 1200-Hz explicit PD clock; it carries torque only.
DRIVE_PI_PHYSICS_RATE_HZ = 1200.0
# Torque channel (Wang 2024): the trackstand mechanism lives at torque level, and a
# 200 Hz velocity loop rejects exactly the micro-forces that produce the balance
# moment. The action is a normalised torque; the actuator's own +/-6.28 N·m clamp and
# the passive losses stay untouched.
DRIVE_EFFORT_SCALE_NM = 6.28
# Human/robot trackstand steering angle: Huang 2012 holds the bar at a fixed 45 deg and
# drives the wheel through it; a rider does the same. 90 deg would let the bike lean on
# a nearly sideways front wheel instead of trackstanding.
STEER_LIMIT_RAD = 0.7854


@configclass
class TrackstandRLActionsCfgV2(TrackstandRLActionsCfgV1):
    """Keep v1 steering; change the rear action from a velocity PI to a raw torque."""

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

    drive = JointEffortActionCfg(
        asset_name="robot",
        joint_names=["rear_wheel_joint"],
        scale=DRIVE_EFFORT_SCALE_NM,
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
    # delta by the old 61.6 rad/s span, so the chatter cost 1.6e-4 per step. Both
    # channels are normalised actions, so 1.0 is the unit.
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
    # max_ratio 4, not the inherited 1: MuJoCo's only residual sim2sim failure is a
    # first-10-step free spin (the DR roll-rate pulse unloads the tyre for a few steps
    # and a 3.3e-4 kg m^2 wheel saturates instantly). With the clamp at 1.0 that spin
    # costs the same as a 0.1 m/s slip, i.e. nothing to model.
    # radius 0.0707 m is the wheel mesh radius the tyre rolls on; 0.1028 was the
    # bounding sphere of the same mesh and overstated every slip by 45%.
    wheel_slip = RewardTermCfg(
        func=balance_wheel_slip_penalty,
        weight=5.0,
        params={"wheel_radius_m": 0.0707, "speed_limit": 0.10, "max_ratio": 4.0},
    )
    # Measured on the torque policy in MuJoCo: episodes ended with 3.1 rad of NET wheel
    # rotation (the wheel crept forward ~0.3 m while the frame circled inside 0.15 m),
    # which is slow orbiting, not a trackstand. The termination alone is a cliff with no
    # gradient, so charge the net angle densely as well; the rock itself (+-1.5 rad)
    # stays nearly free, and the reset-to-zero of `wheel_net_angle` keeps it honest.
    # Weight 8, not 5: at 5 the Isaac policy sat at 1.6% wheel_net failures but MuJoCo
    # still crept ~2 rad per episode (95th percentile at the 7.2 rad cliff), because
    # MuJoCo's contact model biases the roll in one direction. The extra weight buys the
    # margin in Isaac that the mirror does not see.
    wheel_net_penalty = RewardTermCfg(
        func=balance_wheel_net_angle_penalty, weight=8.0, params={"limit_angle": 7.2}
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
    """V1 plant/task with a 50-Hz rear torque channel on a zero-gain actuator."""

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
        # v1's inherited 400-Hz step is too coarse for the measured inertia and
        # DR envelope. 1200 Hz passes the measured-inertia/DR live probe; policy and
        # steering target updates remain 50 Hz.
        policy_dt = self.sim.dt * self.decimation
        self.sim.dt = 1.0 / DRIVE_PI_PHYSICS_RATE_HZ
        self.decimation = round(policy_dt / self.sim.dt)
        self.sim.render_interval = self.decimation
        # Retain all v1 torque/speed limits and separately configured passive losses.
        # The drive action now writes the effort directly, so the actuator must be a
        # pure torque source: any damping here would re-create the velocity loop the
        # torque channel exists to avoid.
        self.scene.robot.actuators["drive"] = self.scene.robot.actuators["drive"].replace(
            stiffness=0.0,
            damping=0.0,
        )
        # V2-only containment: pose/joint/action NaNs must reset, and a dying env's
        # invalid position must not poison rewards before that reset occurs.
        self.terminations.diverged.func = nonfinite_or_extreme_state_v2
        self.rewards.drift_gauss.func = finite_balance_drift_gaussian
