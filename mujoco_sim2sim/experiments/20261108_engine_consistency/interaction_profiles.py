"""Prospectively registered PGS/contact-time-constant interaction, native v2.

This independent extension does not import or alter either frozen profile helper.
It changes the solver and geom solref time constant together; it is deliberately
an interaction test, not a one-factor or inertia case or a PhysX equivalent.
"""

from contextlib import contextmanager
from functools import wraps

import mujoco
import numpy as np


PROFILES = {
    "baseline": {"intervention": "unchanged native v2"},
    "solver_pgs_contact_tau_020": {
        "intervention": "PGS solver and geom contact time constant together",
        "solver": "PGS",
        "geom_solref_time_constant_s": 0.02,
        "unchanged_geom_solref_ratio": 1.5,
        "scope": "prospectively selected interaction; no inertia intervention",
    },
}


@contextmanager
def patched_v2_environment(profile="solver_pgs_contact_tau_020"):
    """Yield actual per-env settings and restore the process-local constructor.

    Enter before native first model/group construction; group copies inherit the
    modified settings. Native reset, controller and all random draws are called
    without wrappers. Already-created models retain their settings on exit.
    """
    from newbike_mujoco_v2.env import BikeBalanceEnv

    if profile not in PROFILES:
        raise ValueError(f"Unknown interaction profile {profile!r}")
    original = BikeBalanceEnv.__init__
    configurations = []

    @wraps(original)
    def init(env, *args, **kwargs):
        original(env, *args, **kwargs)
        if not np.isclose(env.physics_dt, 1 / 1200, rtol=0, atol=1e-15):
            raise ValueError("PGS/contact comparison requires unchanged 1200-Hz physics/PD")
        if profile != "baseline":
            env.model.opt.solver = mujoco.mjtSolver.mjSOL_PGS
            env.model.geom_solref[:, 0] = 0.02
        configurations.append(dict(
            env_index=len(configurations), profile=profile,
            declared_intervention=PROFILES[profile].copy(),
            effective=dict(
                solver=int(env.model.opt.solver), geom_solref=env.model.geom_solref.tolist(),
                physics_dt_s=env.physics_dt, policy_dt_s=env.CTRL_DT, integral_dt_s=env.integral_dt,
                policy_decimation=env.decimation, integral_decimation=env.integral_decimation,
                velocity_limit_mode=env.velocity_limit_mode,
            ),
        ))

    BikeBalanceEnv.__init__ = init
    try:
        yield configurations
    finally:
        BikeBalanceEnv.__init__ = original
