"""Isolated rear-only near-hard native friction constraint ablation.

One model value changes: rear dof_solimp[dof,0] -> 0.9999. Frictionloss stays
0.106 Nm; solref, other solimp values, contacts, controller and clocks stay native.
This retains finite regularization/creep; it does NOT implement exact stiction.
"""
from contextlib import contextmanager
from functools import wraps

import mujoco
import numpy as np

FRICTION_NM = .106
IMPEDANCE = .9999  # MuJoCo's documented maximum, not an exactly rigid constraint.


def apply_rear_friction(model):
    joint = model.joint('rearwheel_joint').id
    dof = int(model.jnt_dofadr[joint])
    if not np.isclose(model.opt.timestep, 1/1200, rtol=0., atol=1e-15):
        raise ValueError('This ablation requires unchanged 1200 Hz physics')
    if not np.isclose(model.dof_frictionloss[dof], FRICTION_NM, rtol=0., atol=1e-12):
        raise ValueError('Expected native rear frictionloss 0.106 Nm before ablation')
    before = model.dof_solimp[dof].copy()
    model.dof_solimp[dof,0] = IMPEDANCE
    return dict(method='rear-native-friction-high-impedance', exact_stiction=False,
                joint='rearwheel_joint', dof=dof, frictionloss_nm=float(model.dof_frictionloss[dof]),
                original_solimp=before.tolist(), applied_solimp=model.dof_solimp[dof].tolist(),
                solref=model.dof_solref[dof].tolist(), physics_hz=1/model.opt.timestep,
                noslip_iterations=int(model.opt.noslip_iterations))


MODES = ('baseline', 'rear_near_hard', 'noslip_all')


def apply_friction_mode(model, mode='rear_near_hard'):
    """Select a predeclared ablation; NoSlip is deliberately global, not rear-only."""
    if mode not in MODES:
        raise ValueError(f'Unknown friction mode {mode!r}')
    dof = int(model.jnt_dofadr[model.joint('rearwheel_joint').id])
    if not np.isclose(model.opt.timestep, 1/1200, rtol=0., atol=1e-15):
        raise ValueError('All comparison cases require 1200 Hz physics')
    result = dict(mode=mode, original_noslip_iterations=int(model.opt.noslip_iterations),
                  original_noslip_tolerance=float(model.opt.noslip_tolerance))
    if mode == 'rear_near_hard':
        result.update(apply_rear_friction(model))
    elif mode == 'noslip_all':
        model.opt.noslip_iterations = 10
        model.opt.noslip_tolerance = 1e-10
        result.update(scope='ALL friction constraints, including steering and contacts',
                      exact_stiction=False, method='global MuJoCo NoSlip postprocessing')
    else:
        result.update(scope='unchanged native baseline', exact_stiction=False)
    result.update(rear_solimp=model.dof_solimp[dof].tolist(), rear_solref=model.dof_solref[dof].tolist(),
                  rear_frictionloss_nm=float(model.dof_frictionloss[dof]),
                  noslip_iterations=int(model.opt.noslip_iterations),
                  noslip_tolerance=float(model.opt.noslip_tolerance))
    return result


def rear_friction_telemetry(model, data):
    """Select only the rear DOF-friction constraint, excluding ground/joint limits.

    Uses the solver Jacobian transpose, so sparse/dense Jacobian storage both work.
    Call after mj_forward or mj_step; returned force belongs to that solver call.
    """
    dof = int(model.jnt_dofadr[model.joint('rearwheel_joint').id])
    selected = ((data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)) &
                (data.efc_id == dof))
    forces = np.where(selected, data.efc_force, 0.)
    generalized = np.zeros(model.nv)
    mujoco.mj_mulJacTVec(model, data, generalized, forces)
    return dict(friction_torque_nm=float(generalized[dof]), constraint_count=int(selected.sum()),
                force_bound_nm=float(model.dof_frictionloss[dof]))


@contextmanager
def patched_v2_environment(mode='rear_near_hard'):
    """Patch new v2 environments in this process only; never write model/source files.

    Enter before the normal evaluator creates its first environment/ViewerEnvGroup.
    Existing environments are untouched. The original constructor is restored even
    on exceptions. A copied, already-patched template remains idempotently patched.
    """
    from newbike_mujoco_v2.env import BikeBalanceEnv
    if mode not in MODES:
        raise ValueError(f'Unknown friction mode {mode!r}')
    original = BikeBalanceEnv.__init__
    configurations = []

    @wraps(original)
    def init(env, *args, **kwargs):
        original(env, *args, **kwargs)
        env.hard_friction_ablation = apply_friction_mode(env.model, mode)
        configurations.append(env.hard_friction_ablation)

    BikeBalanceEnv.__init__ = init
    try:
        yield configurations
    finally:
        BikeBalanceEnv.__init__ = original
