# Milestones

## 2026-12-01 — Trackstand-Balance-v2 reaches 100% timeout

Deterministic evaluation (`play_eval.py`, 64 envs x 1500 steps, seed 42, full domain
randomization, all six termination terms active). The success criterion was
"timeout rate > 90%", i.e. the bike holds the full 30 s horizon.

| checkpoint | mean episode | max | timeout | fallen | drift | yaw | roll RMS | worst lean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `obs15_long/model_11246` | 377.6 (7.55 s) | 20.36 s | 0.0% | 93.5% | 0.0% | 6.0% | 3.13 deg | 26.5 deg |
| `obs15_latfix/model_12250` | 1399.0 (27.98 s) | 30.00 s | 78.8% | 3.0% | 0.0% | 18.2% | 1.80 deg | 5.64 deg |
| **`obs15_h16g/model_13249`** | **1500.0 (30.00 s)** | **30.00 s** | **100.0%** | 0.0% | 0.0% | 0.0% | **1.76 deg** | **4.83 deg** |

Checkpoints are git-ignored (training output); the paths are relative to
`isaaclab_train/logs/rsl_rl/trackstand_rl_v2_rsl/`. Every run keeps its own
`params/env.yaml` beside the weights, which is what the deploy contract reads.

### What actually moved the needle

1. **Observation latency was modelled 4-10x too large.** 1-3 whole steps meant
   20-60 ms; the ROS2 probe measures `roll_age_ms` 0-6 ms plus one 200 Hz CAN packet
   slot. Latency is now sampled in milliseconds (5-20 ms) with sub-step interpolation.
   Timeout 0% -> 78.8%.
2. **Heading was a hidden state.** The gyro channel carries yaw *rate*; the task
   terminates at 30 deg of absolute heading, so a perfectly balanced bike still dies
   by slowly turning (18.2% of episodes). Channel 16 is the spawn-relative heading,
   integrated from the gyro exactly as the bike must (no magnetometer), including the
   per-episode bias residual. Timeout 78.8% -> 100%.
3. **Position (15-channel observation)** had already removed the drift deaths
   (71.8% -> 0%).

### Known limitation at this milestone

The solved policy still balances partly by buzzing the wheel-speed command at the
50 Hz sampling limit (measured 24.9 Hz, 29 sign changes/s). `command_lowpass_tau_s`
(50 ms) was added to the v2 action term to remove that artifact, and a MuJoCo replay
of the same policy reaches only 30.1% timeout against Isaac's 100%, with `yaw_deviation`
dominating. Treat the MuJoCo number, not the 100%, as the transfer estimate until the
smoothed policy is retrained and re-evaluated.
