# Trackstand-Balance-v2 v3 deployment (16 observations, torque)

V3 is a third parallel ROS path: `policy_controller_v3` →
`/trackstand/motor_command_v3` → `motor_mit_io_v3`. The v1 and v2 launch files,
models and backends remain unchanged and v3 is not the default. Run only one
policy and one CAN owner. Do not run replay scripts or other motor writers
alongside deployment.

V3 exists because the trained v2 policy observes **sixteen** channels, five of
which the bicycle cannot measure directly (body-frame linear velocity, two
spawn-relative displacement channels, heading, and the lateral velocity it
never has). Those five are estimated on the bike from the IMU quaternion and
the rear-wheel encoder; everything else is the existing v1 sensor path.

## Policy and command contract

The packaged policy is **model_21447**, DR-trained run
**2026-12-22_02-29-53_odom45_b** (fine-tuned from `torque45_e/model_20449`
through `odom45_a`). It is the first policy trained on the observation the bike
can actually build: `lin_vel`/`offset` come from the wheel-odometry estimator
and the per-episode DR gain 0.65-1.1, not from simulator ground truth. ONNX
SHA256: `f7771013999bc6ffc32ff7110aff9c5aba9512ab591ce2e0cd1ed98e4c75bf78`.
The ONNX stores its weights in a sidecar
`trackstand_rl_v2_rsl_2026-12-22_02-29-53_odom45_b_model_21447.onnx.data`;
**both files must stay together** (the `models/*` install glob copies both, as
it already does for `..._41050.onnx`). The adjacent `.contract.json` is
required; startup checks task, torque action meaning, the ordered 16
observations, the training scales and the model checksum. An 11-input v1/v2
policy is rejected, not silently accepted.

The earlier packaged `model_20449` (`torque45_e`) was trained on the simulator's
ground-truth velocity and is therefore **not** deployable on this contract: fed
the odometry estimate it drops to 11.5% timeout in the mirror. It has been
replaced.

Observations, in order, with the scale applied before the network:

| # | channel | value | source on the bike |
| --- | --- | --- | --- |
| 0-1 | `gravity_y, gravity_z` | corrected IMU quaternion, world down | IMU |
| 2-4 | `ang_vel_x/y/z` | body-frame rad/s | gyro |
| 5-6 | `lin_vel_x, lin_vel_y` | ×20, body-frame m/s | **estimated**: rear-wheel odometry, `lin_vel_y` = 0 |
| 7-8 | `offset_x, offset_y` | ×10, spawn-relative m | **estimated**: dead reckoning |
| 9-10 | `steering_pos, drive_pos` | rad, PhysX 4π rear branch | encoders |
| 11-12 | `steering_vel, drive_vel` | rad/s | encoders |
| 13-14 | `sin_steer, cos_steer` | from `steering_pos` | encoder |
| 15 | `heading` | wrapped to ±π | **estimated**: IMU quaternion yaw |

Actions are a bounded pair of Beta means, identical in meaning to v1:

| channel | scale | condition |
| --- | --- | --- |
| steering target | ×**0.7854 rad** (45°) | clipped to ±0.7854, at most 0.478 rad change per target |
| rear torque | ×6.28 N·m | signed C0 torque law, no velocity target, no PI |

The steering limit is the 45° training envelope, not v1's 90°: the policy was
trained with the bar bounded to 45°, and 90° would let the bike rest on a
sideways front wheel. `params_v3.yaml` therefore sets `steering_limit_rad:
0.7854` and `max_steering_target_rad: 0.7854`, and the motor node refuses to
start if either steering MIT gain (Kp 10, Kd 0.2), the steering limit or the
motor gear/sign parameters differ from the trained values.

| Stage | Nominal frequency | Operation |
| --- | --- | --- |
| IMU publication | 100 Hz | Existing quaternion/gyro node and configuration |
| Policy and ROS targets | 50 Hz | 16 inputs → deterministic bounded Beta means |
| Odometry/heading estimator | 50 Hz | One update per policy observation |
| Steering conditioning | 50 Hz | ×0.7854 rad → ±0.7854 clip → ≤0.478 rad change per target |
| Rear conditioning | 50 Hz | ×6.28 N·m → clip to the encoder's torque range |
| CAN state queries | 100 Hz per query/motor | A3, A2, A1, AE; serialized by one CAN owner |
| MIT dispatch and safety | 200 Hz | Steering position MIT (Kp 10, Kd 0.2) and rear C0 torque |
| State/status/fault topics | Up to 100 / 100 / 100 Hz | State requires fresh encoder pairs from both motors |
| Control diagnostics | Nominal 200 Hz | Per-tick requests, wire fields, feedback |

There is no rear velocity PI in v3. Rear MIT requests Kp=0, Kd=0, with the
torque as the MIT torque field (v1's C0 law). Native feedback/current signs
remain −1 for both motors.

## The estimator

`contracts_v3.V3ObservationEstimator` is the only new physics on the host, and
the training environment and the MuJoCo mirror compute the same quantity:

- **heading** — ZYX yaw of the corrected IMU quaternion minus the yaw latched
  at the episode start, wrapped to ±π. No magnetometer, so this is drift-free
  only in the sense that the IMU fusion holds absolute yaw over the 30 s
  episode; a yaw-drift-free estimate is not claimed.
- **lin_vel_x** — `gain · r · ω_rear` with `r = 0.0707 m` (the mesh rolling
  radius; 0.1028 is that mesh's bounding sphere and overstates travel by 45%),
  `gain = 0.88`, clipped to ±1.0 m/s, then a first-order low-pass with
  τ = 0.05 s. `lin_vel_y` is reported as 0.
- **offset** — trapezoidal dead reckoning of that velocity rotated by the
  estimated heading, i.e. world-frame displacement since the episode start.

The estimator resets on every RC-enabled episode (spawn yaw, velocity filter
state, offset). A backwards timestamp or a non-finite wheel speed raises
instead of publishing a fabricated observation.

## Validation and what it does *not* establish

Retrained policy `odom45_b/model_21447` (the packaged one):

| engine / setting | result |
| --- | --- |
| Isaac deterministic, 64 envs x 1500 steps, seed 42, `--dr` | **98.4%** timeout, roll RMS 1.78 deg, drift mean/max 0.098/0.410 m, yaw mean/max 6.6/27.7 deg |
| MuJoCo, 4 seeds x 64 envs, `--dr` | **88.5%** pooled (232/262): 89.4 / 87.7 / 89.1 / 88.1% |
| MuJoCo, DR on but the reset roll/roll-rate pulse zeroed, 32 envs, seed 42 | **100%** (32/32) |

The MuJoCo failures are dominated by the reset transient, not by the policy:
the mirror rolls the spawned bike about the root origin, which pushes the tyres
up to 5 mm into the floor at a 5 deg DR roll (and lifts them clear of it at a
negative roll, where the bike starts with no contact at all). MuJoCo's contact
solver answers that overlap with a depenetration impulse that unloads the rear
tyre for a few steps, and the 3.3e-4 kg m^2 wheel free-spins to its 61.6 rad/s
limit. The same roll pulse costs nothing in Isaac. An explicit "tyres exactly on
the floor" spawn is worse (47.6%), because a zero-distance contact carries no
normal force at all, so the mirror is left as it is and both numbers are
reported.

Why the previous packaged policy could not be deployed (same mirror, 32 or 64
envs x 1500 steps, seed 42, `model_20449`, trained on ground-truth velocity):

| observation fed to `model_20449` | timeout rate |
| --- | --- |
| simulator ground truth (what it was trained on) | 78.8% |
| heading estimated, velocity/offset ground truth | 78.1% |
| velocity from raw `w*0.1028`, no filter | 4.6% |
| velocity from raw `w*0.1028`, 50 ms / 100 ms low-pass | 55.9% / 41.5% |
| `lin_vel` zeroed / `offset` zeroed only | 0.1% / 25.5% |
| the v3 estimator exactly as deployed, default DR | 11.5% |

So the heading estimate costs nothing measurable, and the velocity estimate is
the whole problem: a policy trained on ground-truth velocity closes a loop the
bike cannot close with a slipping rear wheel. The measured wheel surface speed
correlates 0.91 with the true body velocity (least-squares slope 0.88, residual
RMS 0.024 m/s against an RMS velocity of 0.058 m/s), but free-spin transients
reach 2.4 m/s while the frame moves at 0.1 m/s. The estimator is therefore in
the training loop: the v2 environment integrates the same filter and dead
reckoning at 50 Hz with the same constants, reports that instead of ground truth
for `lin_vel`/`offset`, and randomises the odometry gain per episode over
0.65-1.1 when domain randomisation is on. The ONNX sidecar records which
checkpoint and config the packaged policy came from.

Other limits of the estimate, unchanged by the retrain:

- **Observation delay** is much more destructive for the estimated channels
  than for the measured ones. The bike's measured IMU-to-control latency is
  0-6 ms plus one CAN slot; anything above that eats the estimate.
- **Wheel slip** is not modelled: the rolling radius, tyre contact and encoder
  resolution are assumed constant within an episode. The 0.65-1.1 gain
  randomisation only covers the retrained policy.
- The training environment now also uses the 0.0707 m rolling radius in the
  slip reward; it previously used 0.1028 m and overstated slip by 45%.
- Simulator timeouts, drift and yaw scoring are not added to hardware
  operation: as in v1/v2 they only describe the simulators.

## Build and start on the Pi

Source the Pi's installed ROS distribution first, then:

```bash
cd ~/trackstand_rl/deploy
colcon build --symlink-install --packages-select trackstand_deploy
source install/setup.bash
ros2 pkg executables trackstand_deploy
```

With CAN already configured at 1 Mbit/s, start the following in separate
terminals, each sourced and in `~/trackstand_rl/deploy`:

```bash
ros2 run trackstand_deploy kickstand_driver --ros-args --params-file source/trackstand_deploy/config/params_v3.yaml
ros2 run trackstand_deploy imu_publisher --ros-args --params-file source/trackstand_deploy/config/params_v3.yaml
ros2 run trackstand_deploy motor_mit_io_v3 --ros-args --params-file source/trackstand_deploy/config/params_v3.yaml
ros2 run trackstand_deploy rc_kickstand --ros-args --params-file source/trackstand_deploy/config/params_v3.yaml
ros2 run trackstand_deploy policy_controller_v3 --ros-args --params-file source/trackstand_deploy/config/params_v3.yaml
```

Alternatively, the complete v3 launch is:

```bash
ros2 launch trackstand_deploy trackstand_v3.launch.py
```

`params_v3.yaml` is `params.yaml` with the node names swapped to the v3 pair
and the two 45° steering limits; every hardware parameter (CAN interface,
motor IDs, signs, gear ratios, IMU transform, servo pose, CRSF channels) is
identical. Without RC, launch with `use_rc:=false` and run
`ros2 run trackstand_deploy manual_kickstand` in another sourced terminal; see
[manual control](MANUAL_KICKSTAND.md).

Read-only staging is the same as v1/v2: `-p dry_run:=true` on the **motor
node** queries real feedback but sends no motion, B1, F0 or CD writes. Leave
`kickstand_driver` stopped and support the bike; RC-up still requests stands
up even in dry-run. Do not change `dry_run` on a live node.

## Arming, telemetry and recovery

V3 keeps the existing RC flow (down disables, a ready up transition starts
balancing, down requests support immediately) and the existing freshness,
lean/inversion, fault-latch, five-degree arming/recovery and hard-fault
restart requirements. It adds one cross-check: `policy_controller_v3` only arms
on `/trackstand/motor_status` from a backend that reports
`task=Trackstand-Balance-v2`, `drive_action=torque_nm`,
`motor_command_topic=/trackstand/motor_command_v3`, `mit_config_ready=true`,
gains 10 / 0.2, `steering_limit_rad=0.7854` and the 50/100/200 Hz rates. A v1
or v2 backend, or a stale status, is a `v3_motor_backend_not_ready` /
`v3_motor_backend_timeout` readiness reason and latches a fault if it happens
while balancing.

`/trackstand/motor_command_v3` is a `Float64MultiArray` of
`[enable, steering_target_rad, drive_torque_nm]` with the required label
`motor_command_torque_v3:enable,steering_target_rad,drive_torque_nm`. Other
topic names are retained (`/trackstand/observation` with a `trackstand_v3:`
layout, `/trackstand/raw_action`, `/policy_timing`, `/policy_event`,
`/status`, `/motor_state`, `/motor_status`, `/motor_fault`, `/motor_control`
with the `motor_control_mit_torque_v3` layout, `/motor_event`). The
seven-field `motor_state_v3` is unchanged.

Persistent-settings behaviour is v1's, not v2's: `motor_mit_io_v3` inherits
the v1 backend, so powered startup confirms both motors disabled, writes
steering B1 once per process, verifies the A3/F1 zero and the steering F0
range readback, and never writes a rear B1. There is no v2 settings journal
for v3; the v2 `recover_pending_settings` command belongs to `motor_mit_io_v2`
only. `mit_total_torque_clamp_verified` is reported as false, exactly as in
v1/v2.

Record, for example:

```bash
ros2 bag record -o v3_deployment \
  /trackstand/imu /trackstand/kickstands_up /trackstand/kickstands_command \
  /trackstand/observation /trackstand/raw_action /trackstand/motor_command_v3 \
  /trackstand/motor_state /trackstand/motor_control /trackstand/motor_status \
  /trackstand/motor_fault /trackstand/motor_event /trackstand/status \
  /trackstand/policy_timing /trackstand/policy_event /rosout
```

The first unsupported run should follow the same checklist as
[HARDWARE_CHECKLIST.md](HARDWARE_CHECKLIST.md), plus one v3-specific check:
confirm that `/trackstand/observation` channels 5-8 stay near zero while the
bike is held upright and stationary (they are estimates, not encoder echoes),
and that pushing the supported bike forward moves `lin_vel_x` in the expected
direction.
