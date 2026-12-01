# MuJoCo rear-wheel characterization

Run from the repository root, with the existing MuJoCo v2 Python environment:

```bash
python3 mujoco_sim2sim/experiments/drive_v2_characterization.py
```

No policy/checkpoint, ROS or CAN is used. The script removes the floating-base
joint **in memory**, fixes the frame at an airborne position, and leaves all
three hinge joints intact. Steering receives zero actuator torque. Source XML,
meshes, inertias, masses and existing simulation code are not modified.

The shared simulator plan exactly matches the hardware default: +0.1, -0.1,
+0.2, -0.2, …, +30, -30 rad/s; each hold is five seconds followed by two seconds
of disabled coasting. Five ±4-rad/s sines at 0.5, 1, 2, 5 and 10 Hz follow, each
ten seconds plus the same rest. This is 605 trials / 4260 **simulated** seconds;
execution runs faster than real time, not wall-clock paced.

Defaults retain native v2: physics/proportional torque calculation 1200 Hz,
velocity-target updates and integral 200 Hz, P=0.3, I=3.3, total applied actuator
torque clipped to ±6.28 Nm, rear frictionloss 0.106 Nm and viscous damping zero.
The native joint-speed projection approximation (±61.6 rad/s rear) is retained.
Integral resets at every trial and on disable. Disabled rest means **zero
actuator torque**, not a zero-velocity command; passive friction still acts.
There is no policy, observation noise, domain randomization, task termination
or automatic respawn. The plan's target clock is 200 Hz, not a 50-Hz policy.

This preserves the simulator model for diagnosis: it does **not** emulate CAN
latency, MIT quantization, stale hardware feedback, or the unverified hardware
total-torque clamp. Those differences must remain visible in later comparisons.

Short checks and parameter options:

```bash
python3 mujoco_sim2sim/experiments/drive_v2_characterization.py --max-trials 2
python3 mujoco_sim2sim/experiments/drive_v2_characterization.py --start-trial 599 --max-trials 7
python3 mujoco_sim2sim/experiments/drive_v2_characterization.py --physics-hz 800 --log-hz 200
```

Subsets start from rest; they do not reproduce omitted controller/motion history.
`--amplitude`, `--frequencies` and `--sine-duration` customize the sine suite.
`--output FILE.csv` selects an unused output path; otherwise timestamped files
are saved in `mujoco_sim2sim/experiments/logs/`. The CSV is accompanied by a plan
CSV and metadata JSON with source hashes, controller settings and fixture checks.

CSV samples default to every physics step (1200 Hz, about 5.1 million rows for
the full plan). `--log-hz 200` reduces file size but can miss brief torque peaks;
the JSON maximum torque is measured over all physics steps regardless.
Time, velocity and multi-turn position describe
the **end** of a physics step; target, PI and forces describe its preceding
integration interval. `actuator_torque_nm` is `qfrc_actuator` (unit motor gear),
the appropriate comparison with hardware current-derived torque. `passive_torque_nm`
is only `qfrc_passive`; MuJoCo's Coulomb frictionloss appears in the separately
logged `constraint_torque_nm`. `generalized_net_torque_nm` is
`qfrc_smooth + qfrc_constraint = M*qacc`, not motor/shaft torque. Isaac-style
solver joint effort is blank, as are unavailable hardware quantities; no current,
CAN frames or motor fault/temperature readings are invented. Positions are
cumulative relative to startup and additionally relative to each trial start.

Validation command:

```bash
python3 -m pytest -q mujoco_sim2sim/experiments/tests/test_drive_v2_characterization.py
```
