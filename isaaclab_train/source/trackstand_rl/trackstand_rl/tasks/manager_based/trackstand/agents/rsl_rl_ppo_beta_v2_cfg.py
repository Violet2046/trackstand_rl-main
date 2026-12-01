"""V2 Beta/PPO settings with a modestly wider policy/value network."""

from isaaclab.utils.configclass import configclass

from .rsl_rl_ppo_beta_cfg import TrackstandRLBetaPPORunnerCfg


@configclass
class TrackstandRLVelocityBetaPPORunnerCfg(TrackstandRLBetaPPORunnerCfg):
    """Increase v2 capacity and entropy bonus; use a fixed learning rate.

    The inherited KL-adaptive schedule ratchets the rate x1.5 per mini-batch
    whenever KL < desired_kl/2, i.e. up to 20 times per iteration, so it saturates
    at the 1e-2 cap on the first iteration and the configured rate is never used
    (2152 of 2170 logged iterations in the 2026-11-30 run). A fixed 1e-3 keeps the
    rate at the intended order of magnitude for the whole run.
    """

    actor = TrackstandRLBetaPPORunnerCfg().actor.replace(hidden_dims=[64, 64])
    critic = TrackstandRLBetaPPORunnerCfg().critic.replace(hidden_dims=[64, 64])
    algorithm = TrackstandRLBetaPPORunnerCfg().algorithm.replace(
        entropy_coef=0.05,
        schedule="fixed",
        learning_rate=1.0e-3,
        # gamma=0.99 at 50 Hz is a 2 s credit horizon, which is shorter than the
        # episodes themselves: surviving past the current failure time cannot pay
        # off. 0.995 lifts the horizon to ~4 s so longer holds become valuable.
        # 0.999 was tried for the 30 s criterion and the training length fell
        # 186 -> 158 steps, so the horizon increase alone does not help.
        gamma=0.995,
    )
    experiment_name = "trackstand_rl_v2_rsl"
