# Isolated rear friction ablation — 2026-11-08

This helper does not edit production source or models. It supports three fixed,
predeclared modes for the existing v2 evaluator:

| Mode | In-memory changes | Interpretation |
|---|---|---|
| `baseline` | None | Original regularized native friction |
| `rear_near_hard` | Rear `dof_solimp[dof,0] = 0.9999` only | Primary rear-only, near-hard approximation; finite creep remains |
| `noslip_all` | `opt.noslip_iterations = 10`, `opt.noslip_tolerance = 1e-10` only | Broader diagnostic affecting **all** friction constraints, including steering and contacts |

Both treatments retain rear `frictionloss = 0.106 Nm`, original rear
`solref = [0.02, 1]`, other impedance entries, masses, inertia, actuator law,
gains, PI state handling, DR and policy. No velocity snapping or actuator-only
threshold logic is introduced. Physics remains 1200 Hz; native v2 policy and
integral clocks remain 50 and 200 Hz. This is an ablation, not a calibrated motor
model or proof of exact Isaac Lab equivalence.

For friction constraints MuJoCo uses zero residual, hence the impedance at zero
(`d0`). Values are internally bounded below one, so increasing `d0` does not
produce mathematically exact sticking. Native constraints respond to total
coupled generalized forces, including externally applied torque; they do not
simply zero an actuator command below a threshold. NoSlip is deliberately a
separate global experiment and cannot isolate rear friction alone.

References: [MuJoCo friction loss](https://mujoco.readthedocs.io/en/stable/modeling.html#friction)
and [NoSlip solver](https://mujoco.readthedocs.io/en/stable/computation/index.html#noslip-solver).

## API for the evaluation analyst

Add this directory and `mujoco_sim2sim/src` to `sys.path`, then:

```python
from hard_friction import patched_v2_environment, rear_friction_telemetry

with patched_v2_environment('rear_near_hard') as configurations:
    # Call the existing v2 evaluator; it creates the first bike and its clones.
    # Preserve its checkpoint, seed, DR, horizon, clocks and pure-survival options.
    ...
```

The context restores the original constructor on exit. Only newly created
models are changed; existing caller models are copied by the native constructor.
`configurations` records actual per-environment settings. A cloned template can
already have the changed impedance; therefore its `original_solimp` means
**before this application**, not necessarily the unmodified baseline. Use the
baseline capture and protected manifest as the authoritative comparison.

`apply_friction_mode(model, mode)` also supports a directly owned model.
`rear_friction_telemetry(model, data)` selects only the rear DOF-friction row and
uses the solver Jacobian transpose to return its generalized torque. This excludes
contact and limit forces present in aggregate `qfrc_constraint`. Call it after an
existing solver call; do not add `mj_forward` to a policy loop just for logging.
One sample after a policy step is not full-rate constraint telemetry.

## Focused fixture validation

```bash
python3 -m unittest discover \
  -s mujoco_sim2sim/experiments/20261108_hard_friction \
  -p test_hard_friction.py -v
```

Seven tests pass; `fixture_results.json` contains 24 CPU-only probes on the native
fixed-airborne bike model. No policy or hardware was run by this implementation
worker. Both signs were tested. Representative five-second holds from rest:

| Applied magnitude | Baseline final speed / displacement | Near-hard final speed / displacement |
|---|---:|---:|
| 0.105 Nm | 0.336353 rad/s / 1.67849 rad | 0.000302747 rad/s / 0.00151111 rad |
| 0.107 Nm | Not required by this comparison | Approximately 15.174 rad/s / 37.94 rad |

Near-hard tests also cover zero and ±0.05 Nm. The declared subthreshold acceptance
bounds are speed below 0.0004 rad/s and five-second displacement below 0.002 rad;
these are **approximation bounds**, not zero-motion claims. In the isolated NoSlip
fixture, ±0.105 Nm displacement stays around 1e-15 rad, but this does not guarantee
exact sticking in every coupled/contact configuration.

Moving coasts from ±3 rad/s dissipate energy, and measured rear friction torque
never exceeds 0.106 Nm. External-load checks show that ±0.12 Nm motor torque with
opposing ∓0.07 Nm remains near-stuck, while ±0.05 Nm plus assisting ±0.06 Nm breaks
away. These tests prevent confusing actuator torque with total joint loading.

Array/option comparisons verify only the named fields change. Constructor patch
restoration, DR-reset persistence and unchanged native 24 physics steps per policy
step / six per integral update are tested. `protected_manifest.json` records
production Python/XML hashes before implementation; the final test verifies all
remain unchanged. Full policy evaluation and interpretation belong to the
separate evaluation report.
