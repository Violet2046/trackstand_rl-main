# Isaac Lab rear velocity characterization

Run with the repository's Isaac Lab Python environment, from any working directory:

```bash
/home/lmbike/IsaacLab/_isaac_sim/python.sh \
  /home/lmbike/trackstand_rl/isaaclab_train/experiments/drive_v2_characterization.py \
  --headless --device cuda:0
```

For a 14-second simulation smoke test, append `--max-trials 2`. To inspect high
speed, both directions and the first sine, use `--start-trial 599 --max-trials 3`
(26 simulated seconds). `--output DIRECTORY` chooses a new output directory;
existing directories are never overwritten. A later starting trial begins from
rest, not from the state/history of omitted trials.

The full plan matches the hardware characterization: +0.1, -0.1, +0.2, -0.2,
through +30, -30 rad/s (600 five-second holds), each followed by two seconds of
coasting; then ±4 rad/s sine commands at 0.5, 1, 2, 5 and 10 Hz, ten seconds each
with the same rests. Total: 4260 simulated seconds, independent of wall time.
Sine parameters can be changed with `--amplitude`, `--frequencies` and
`--sine-duration`.

This is a fixed-base, airborne fixture with no ground plane, policy, domain
randomization or automatic episode resets. The current v2 USD, inertia and rear
passive friction remain unchanged. A fixed joint supports the bike at height
1 m. Steering's active gains are zero for this rear-only experiment. The
articulation root is selected explicitly at `/Geometry`, where Isaac Lab's
fixed-root helper moves the articulation API.

The experiment target updates at **200 Hz**, matching the hardware test rather
than the 50 Hz training policy. The native v2 `IntegralJointVelocityAction`
updates its external integral at 200 Hz, while `IdealPDActuator` computes
`clip(0.3 × velocity_error + integral, ±6.28 Nm)` at every **1200 Hz physics step**.
Integral gain is 3.3 Nm/rad; its native anti-windup and first-sample behavior are
retained. Each trial starts with cleared integral history; sine target changes
do not clear it. During the two-second disabled interval, active P and integral
are both zero, preserving passive friction and coasting. A zero velocity target
with P active would brake the wheel, so it is deliberately not used as disable.

This faithfully tests the **simulation's native controller**, not a CAN emulator:
there is no packet quantization, asynchronous A2 feedback, hardware current
loop, bus delay or verified firmware torque clamp. The native simulator's ideal
±6.28 Nm clamp is retained; unlike firmware, it is directly testable.

Outputs: `samples.csv`, `plan.csv`, `metadata.json`. Default logging records every
physics step: approximately **5.1 million rows** for the full plan, potentially
more than 1 GB. Use `--log-hz 100` or `--log-hz 200` for smaller logs, with the explicit limitation
that short torque transients can disappear between samples.

CSV `time_s`, velocity and position describe the **end** of each physics step;
`input_velocity_rad_s`, target, computed/applied actuator torque and integral
refer to the preceding integration interval. `position_rad` is cumulative angle
unwrapped at physics rate from PhysX's 4π branch, relative to the initial angle;
`trial_position_rad` additionally subtracts each trial's start. `raw_position_rad`
retains PhysX's native position. No positions are reset between trials or rests.
Blank target during rest means disabled, not velocity regulation to zero.

`actuator_torque_nm` is the applied motor effort. `solver_joint_effort_nm` is
PhysX's projected joint-axis effort and includes solver effects; it is not a
motor-current measurement. Separate passive torque is unavailable and remains
blank. The metadata records controller/friction settings, body masses/inertias,
source/model hashes and timing. Runtime checks verify the P+I equation, torque
clamp, zero active torque during rest and the fixed-base fixture. No hardware
commands are issued.


The logger buffers one phase on the simulation device and transfers/writes it
at phase end. This removes per-sample Python scalar readbacks and CSV writes
from the physics loop; the input action tensor is also reused. Physics-rate
state and controller checks are retained, including non-finite detection, but
the host sees a failed check only at phase end (normally up to five or ten
simulated seconds later). Completed buffered samples are flushed on a handled
interruption; an abrupt process kill can lose the unfinished phase. CSV write
failures retain the count of rows successfully written. Root-state checks remain
at phase boundaries. `core_loop_wall_seconds` records loop and output time,
excluding application/fixture startup; it is not simulated time.

For this one-bike fixture, the CPU backend is also available:

```bash
/home/lmbike/IsaacLab/_isaac_sim/python.sh \
  /home/lmbike/trackstand_rl/isaaclab_train/experiments/drive_v2_characterization.py \
  --headless --device cpu --start-trial 599 --max-trials 3
```

A matched 26-second characterization on this computer took 35.39 seconds of core
loop time on CPU versus 60.91 seconds on GPU. Maximum CPU/GPU differences were
0.000382 rad/s in speed, 0.000115 Nm in applied torque and 0.0000191 rad in
cumulative angle. This is one short benchmark, not full-suite equivalence or a
universal CPU advantage. The default device is unchanged. The GPU buffering
change alone measured only a 1.9% wall-time reduction in a single pair, too small
to claim a dependable speedup. See the optimization report for exact conditions.
