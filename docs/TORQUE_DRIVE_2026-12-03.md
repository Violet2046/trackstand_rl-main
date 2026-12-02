
## 2026-12-03 — torque channel (`feature/torque-drive`): Isaac 100%, MuJoCo 78% and why

Branch `feature/torque-drive`, off `489b7013`. Wang 2024's point is that the trackstand
mechanism lives at **torque** level: a velocity servo rejects exactly the micro-forces
the balance moment is made of. This branch therefore replaces the rear
velocity-target-plus-200-Hz-PI with one normalised torque action.

### What changed

| layer | before | now |
| --- | --- | --- |
| Isaac action | `IntegralJointVelocityAction`, `[-1,1]*61.6 rad/s`, 50 ms lag, 200 Hz PI, `kd=0.30` | `JointEffortAction`, `[-1,1]*6.28 N m`, no lag, no PI |
| Isaac actuator | `IdealPDActuator` stiffness 0 / damping 0.30 | `IdealPDActuator` stiffness 0 / damping 0 (a torque source; any damping rebuilds the loop) |
| MuJoCo drive | velocity PI + command low-pass + outer wheel-angle servo | `computed_torque[1] = action[1]*6.28`, clamped by the actuator only |
| MuJoCo contract | `DRIVE_SCALE=61.6` rad/s, `DRIVE_KP/KD`, `DRIVE_INTEGRAL_*`, `DRIVE_COMMAND_TAU_S` | `DRIVE_ACTION="torque"`, `DRIVE_SCALE=6.28 N m`, `DRIVE_KD=0` |
| policy contract | requires `:IntegralJointVelocityAction` | requires `:JointEffortAction` + zero rear stiffness **and** damping |
| termination | read the PI's `error_rad/torque_nm/previous_error` | only pose/joint state + the wheel-angle counter |
| tests | `test_trackstand_velocity_v2.py` (21 tests of the velocity contract) | deleted: it asserts a contract v2 no longer has; `test_trackstand_numerics_v2.py` covers the torque contract (30 tests) |

Two reward changes were needed once the failures were measured (see below):

- `wheel_net_penalty` = `-(theta/7.2)^2` at weight **8**: the `wheel_net` termination is a
  cliff with no gradient, and the torque policy drifted to 3.1 rad of net wheel rotation
  per episode (0.32 m of rolling while the frame circled inside 0.15 m).
- `wheel_slip` clamp raised from 1.0 to `max_ratio=4.0`: with the clamp at 1 a saturated
  free spin cost exactly what a 0.1 m/s slip cost, so the drive could not see the
  difference between "broke traction a little" and "the wheel is running at its 61.6 rad/s
  limit".

### Training

A torque policy cannot be warm-started from a velocity policy as a *policy* -- the action
head means something else -- so both were tried:

| run | start | result |
| --- | --- | --- |
| `torque45_a` | from scratch, 2000 iters stopped at 167 | **failed**: 99.8% fallen, 22-step episodes, reward flat at 3.7 for 70 iterations. Freezing the wheel to satisfy `wheel_net` is a local optimum, and a frozen wheel cannot balance (Guo 2024). |
| `torque45_b` | resume `obs15_steer45/model_18444`, 1000 iters | 98.4% Isaac-side training timeout at 18990, but only 6.1% `wheel_net` and MuJoCo 72.7% |
| `torque45_c` | + `wheel_net_penalty` 5.0, 600 iters | Isaac **98.4%** / MuJoCo 80.3%/76.5% (seeds 42/7) |
| `torque45_d` | + weight 8.0, 500 iters | Isaac **100%** / MuJoCo 77.6%/81.8%/76.1%/73.5% -- pooled 77.2% |
| **`torque45_e`** | + `wheel_slip max_ratio=4`, 500 iters | Isaac **100%** / MuJoCo 78.8%/81.3%/75.0%/77.3% -- **pooled 78.1%** (203/260) |

Deterministic Isaac criterion (`play_eval.py`, 64 envs x 1500 steps, seed 42, `--dr`):
`torque45_e/model_20449` -> timeout **100%**, no termination fired, roll RMS 1.96 deg,
mean/max drift 0.113/0.294 m, mean/max heading 4.56/21.37 deg.

### The residual MuJoCo gap is one artefact, measured three ways

Every MuJoCo failure on every seed is a first-episode `wheel_net` death **8-14 steps
(0.16-0.28 s) long**, not a slow creep:

1. **All failures sit in the first 10 steps.** `torque45_e` seed 42: 14 `wheel_net` of 66
   episodes, lengths 8-14; episodes that reach the horizon carry only +1.0 rad of net
   rotation.
2. **The rear tyre is unloaded while it happens.** Instrumented trace of the first 10
   steps: envs that die show rear-wheel contact count `0` for 5-10 steps and the wheel
   velocity pinned at 61.6 rad/s; envs that survive show contact `1` throughout and
   0.6-2 rad/s.
3. **Remove the trigger and MuJoCo passes.** With DR on but the initial roll/roll-rate
   pulse forced to zero, the same policy reaches **96.9%** (31/32) instead of 79%.

The mechanism: `reset_root_state_uniform` writes the rolled pose about the root origin,
which pre-penetrates one tyre by a few tenths of a millimetre. PhysX resolves that inside
its solver (`max_depenetration_velocity=1.0`); MuJoCo answers with a depenetration
impulse that throws the 2.4 kg bike several millimetres up (`v_z +0.53 m/s` after one
step). Airborne, the 3.3e-4 kg m^2 drive wheel free-spins to the 61.6 rad/s limit in two
steps and the wheel-angle guard fires before the policy can react.

What was ruled out, with numbers: torque response at reset matches between engines
(`action 0.05/0.3/1.0` -> `+0.0021/+0.3247/+1.0462 rad` in Isaac vs
`+0.0032/+0.3449/+1.0330 rad` in MuJoCo); softer contacts make it worse
(`solref .02/1.0` -> 72.7%, `.05/1.0` -> 55.0% vs 79.4% reference); the failure does not
correlate with the sampled tyre friction (0.641 vs 0.663), mass scale (1.012 vs 1.014) or
observation delay (12.5 vs 13.0 ms); lifting the spawn out of penetration does not help
(the tyre then has no normal force for one step, which is the same free-spin window);
and neither reward change (net-angle weight 8, slip clamp 4) moves the MuJoCo number,
because Isaac never reaches those states often enough to learn from them.

### Verdict

| criterion | measured |
| --- | --- |
| Isaac deterministic timeout (target > 90%) | **100%** |
| Isaac roll RMS / drift / heading | 1.96 deg / 0.113 m / 4.56 deg |
| MuJoCo pooled 4 x 64 episodes, DR (target 95%) | **78.1%** |
| MuJoCo with DR but no initial roll/roll-rate pulse | 96.9% |

The torque channel is a better *model* of the hardware and a cleaner policy (Isaac 100%,
no chatter, 1.96 deg roll RMS), but it does **not** meet the 95% sim2sim target on this
mirror. The next lever is not training: it is one of

- give MuJoCo a speculative/contact-margin model so the tyre carries load at a zero
  penetration spawn (the direct analogue of PhysX's depenetration limit), or
- decide whether the `wheel_net` guard should tolerate the first few hundred
  milliseconds (the guard exists to stop the bike driving away, which `drifted` and
  `yaw_deviation` already cover).

Both change what the number means, so they are left as a decision rather than applied
here.
