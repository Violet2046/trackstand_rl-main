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

## 2026-12-01 (later) — 50 ms command lag: chatter removed, transfer doubles

`obs15_smooth/model_14248` is `model_13249` retrained 1000 iterations with the 50 ms
first-order lag on the wheel-speed command (Isaac action term and MuJoCo mirror).

| policy | Isaac timeout | Isaac mean | drive speed mean/max | roll RMS | MuJoCo timeout | MuJoCo mean |
| --- | --- | --- | --- | --- | --- | --- |
| `model_13249` | 100.0% | 30.00 s | 8.17 / 61.60 rad/s | 1.76 deg | 30.1% | 16.27 s |
| **`model_14248`** | **96.9%** | **29.96 s** | **3.57 / 30.35 rad/s** | 1.93 deg | **54.9%** | **22.54 s** |

- The buzz is gone in effect: mean |wheel speed| fell from 8.4 to 1.5 rad/s, and the
  bike now holds a real lean (mean |roll| 14.5 deg in the MuJoCo trace) instead of
  vibrating around vertical. The visible handlebar/rear-wheel twitch is gone.
- Isaac pays 3.1 points of timeout for it (96.9% vs 100%), still above the 90% bar;
  min episode length is 1429 steps (28.6 s).
- MuJoCo transfer almost doubles (30.1% -> 54.9%), which confirms the buzz was a
  solver artifact rather than transferable control.
- Remaining sim2sim gap is `yaw_deviation` (26 of 71 MuJoCo episodes): the MuJoCo tire
  and contact model lets the bike yaw further than PhysX does, so the heading loop
  learned in Isaac over-rotates. Verified separately that the heading channel's sign
  and frame match the Isaac contract, so this is plant fidelity, not a contract bug.

## 2026-12-01 (final) — heading integrated at physics rate: MuJoCo above 90%

The yaw deaths were not plant physics. Measuring the heading the policy observes
against the simulator's own heading showed 5-34 deg of divergence, sometimes with the
opposite sign: the integral ran once per 20 ms policy step on a yaw rate that the
balanced policy reverses every step, so it aliased and random-walked. Integrated at the
1200 Hz physics rate instead (`POST_PHYSICS_STEP` callback in `TrackstandRLEnvV2`, the
same hook as the net wheel angle), the estimate tracks truth to 0.01-0.55 deg.

| checkpoint | Isaac timeout | Isaac roll RMS | MuJoCo timeout | MuJoCo mean |
| --- | --- | --- | --- | --- |
| `obs15_yaw2/model_15247` | 100% | 1.49 deg | 64.6% | 25.38 s |
| **`obs15_hirate2/model_16246`** | **100%** | **1.73 deg** | **91.4% pooled** | **28.44 s** |

MuJoCo per seed (64 episodes each): 96.9% / 87.5% / 95.3% / 84.6% for seeds
42 / 7 / 3 / 123; pooled 234 of 256 episodes, dominant remaining failure is falling
(16) rather than heading (7). Full change list: `docs/CHANGES_2026-12-01.md`.



## 2026-12-03 — torque channel: Isaac 100%, MuJoCo 78.1%, root cause identified

Branch `feature/torque-drive`. The rear channel is a 50-Hz normalised torque
(`[-1,1]*6.28 N m`) written straight to a zero-stiffness/zero-damping actuator on both
engines, replacing the velocity target with its 200 Hz PI.

| checkpoint | Isaac timeout | Isaac roll RMS | MuJoCo timeout (64 eps/seed) | pooled |
| --- | --- | --- | --- | --- |
| `torque45_c/model_19549` | 98.4% | 1.94 deg | 80.3 / 76.5% (seeds 42/7) | -- |
| `torque45_d/model_19999` | 100% | 1.94 deg | 77.6 / 81.8 / 76.1 / 73.5% | 77.2% (207/268) |
| **`torque45_e/model_20449`** | **100%** | **1.96 deg** | **78.8 / 81.3 / 75.0 / 77.3%** | **78.1%** (203/260) |

The 95% sim2sim target is NOT met. The residual is a single, fully characterised artefact:
every MuJoCo failure is an 8-14 step `wheel_net` death in the first episode, during which
the rear tyre carries no contact (count 0 for 5-10 steps) and the 3.3e-4 kg m^2 drive
wheel free-spins to its 61.6 rad/s limit. MuJoCo ejects the pre-penetrated spawn pose
(`v_z +0.53 m/s` after one step) where PhysX resolves the same penetration inside its
solver. With the DR roll/roll-rate pulse forced to zero the same policy reaches 96.9%.
Details, ruled-out hypotheses and the two remaining options: `docs/TORQUE_DRIVE_2026-12-03.md`.


## 2026-12-21 — v3 16-channel deploy path, odometry observation in training

The bike can measure eleven of the sixteen channels the torque policy observes.
Added (branch `feature/torque-drive`):
`policy_controller_v3` / `motor_mit_io_v3` / `contracts_v3.py` /
`params_v3.yaml` / `trackstand_v3.launch.py` plus the `model_20449` ONNX
contract; the missing five channels are estimated (IMU yaw heading, rear-wheel
odometry 0.88*0.0707*w with a 50 ms low-pass, dead-reckoned displacement).

Training and the MuJoCo mirror now feed that same estimate instead of ground
truth (per-episode gain DR 0.65-1.1), and the slip reward uses the 0.0707 m
rolling radius instead of the 0.1028 m bounding sphere.

| observation fed to `model_20449` (MuJoCo, DR on) | timeout |
| --- | --- |
| ground truth | 78.8% |
| v3 estimator, delay 0 | 26.9% |
| v3 estimator, delay 5-20 | 11.5% |
| v3 estimator, delay 20 | 0.2% |

The retrain (warm-start from `torque45_e/model_20449`, `--dr`) is pending CUDA
availability; the 99% real-bike goal depends on it. Details:
`deploy/docs/V3_DEPLOYMENT.md`, `docs/CHANGES_2026-12-01.md`.

## 2026-12-22 — odom45_a/b/c: deploy-realistic observation, MuJoCo 78.1% -> 88.5%

The v2 policy now trains on the observation the bike can build (wheel-odometry
`lin_vel`/`offset`, heading from the IMU quaternion yaw) instead of simulator
ground truth. Three fine-tune stages:

| run | Isaac deterministic | MuJoCo pooled (4 x 64, DR) |
| --- | --- | --- |
| `odom45_a/model_21048` | 98.4% | 77.3% (211/273) |
| **`odom45_b/model_21447`** | **98.4%** | **88.5%** (232/262) |
| `odom45_c/model_21846` | 98.4% | 86.5% (225/260) |

`odom45_b/model_21447` is exported into the v3 deploy package and replaces
`model_20449` (11.5% on the deploy observation). The remaining MuJoCo deaths are
the reset roll/depenetration transient: with the DR roll pulse zeroed the same
policy is 100% (32/32). The 95% sim2sim target is not met yet. Details:
`deploy/docs/V3_DEPLOYMENT.md`, `docs/CHANGES_2026-12-01.md`.
