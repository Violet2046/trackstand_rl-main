"""Process-local, predeclared engine sensitivity profiles for native v2.

These are diagnostic interventions, not a PhysX implementation or an identified
real-bike model. Enter before the evaluator builds its first model/environment;
ViewerEnvGroup then copies that model without changing its seed streams. No
source, policy, model asset, controller equation or clock is changed on disk.
"""

from contextlib import contextmanager
from functools import wraps
import inspect
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CYLINDER_MJCF = ROOT / "mujoco_sim2sim/models/trackstand_rl_0916_bike_cylinder/trackstand_rl_0916.xml"

# Plain JSON-compatible metadata: the analyst writes this alongside run identity.
PROFILES = {
    "baseline": {"intervention": "unchanged native v2"},
    "velocity_none": {"intervention": "velocity_limit_mode", "value": "none"},
    "cylinder": {"intervention": "loader asset", "value": str(CYLINDER_MJCF.relative_to(ROOT))},
    "rear_near_hard": {"intervention": "dof_solimp[dof, 0]", "joints": ["rearwheel_joint"], "value": 0.9999},
    "steer_near_hard": {"intervention": "dof_solimp[dof, 0]", "joints": ["steering_joint"], "value": 0.9999},
    "both_near_hard": {
        "intervention": "dof_solimp[dof, 0]",
        "joints": ["rearwheel_joint", "steering_joint"],
        "value": 0.9999,
    },
    "noslip_all": {
        "intervention": "global NoSlip (joint and contact friction)",
        "noslip_iterations": 10,
        "noslip_tolerance": 1e-10,
    },
    "implicitfast": {"intervention": "integrator", "value": "implicitfast"},
    "implicit": {"intervention": "integrator", "value": "implicit"},
    "solver_cg": {"intervention": "solver", "value": "CG"},
    "solver_pgs": {"intervention": "solver", "value": "PGS"},
    "newton_iterations4": {"intervention": "Newton iteration budget", "iterations": 4},
    "newton_iterations16": {"intervention": "Newton iteration budget", "iterations": 16},
    "contact_tau_020": {"intervention": "geom_solref[:, 0]", "value_s": 0.02, "unchanged_ratio": 1.5},
    "contact_ratio_100": {"intervention": "geom_solref[:, 1]", "value": 1.0, "unchanged_time_constant_s": 0.005},
    "dynamic_friction_proxy": {
        "intervention": "use sampled dynamic draw for MuJoCo's single sliding coefficient after each native DR draw",
        "source": "dr.tire_dynamic_friction",
        "separate_static_dynamic_model": False,
    },
}


def _serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _serial(item) for key, item in value.items()}
    return value


def _configuration(env, profile, index):
    """Record effective per-env fields, including values inherited by model copies."""
    model = env.model
    dofs = {name: int(model.jnt_dofadr[model.joint(name).id])
            for name in ("steering_joint", "rearwheel_joint")}
    return _serial(dict(
        env_index=index,
        profile=profile,
        declared_intervention=PROFILES[profile].copy(),
        effective=dict(
            velocity_limit_mode=env.velocity_limit_mode,
            integrator=int(model.opt.integrator),
            solver=int(model.opt.solver),
            iterations=int(model.opt.iterations),
            noslip_iterations=int(model.opt.noslip_iterations),
            noslip_tolerance=float(model.opt.noslip_tolerance),
            motor_dofs=dofs,
            motor_solimp={name: model.dof_solimp[dof].copy() for name, dof in dofs.items()},
            motor_solref={name: model.dof_solref[dof].copy() for name, dof in dofs.items()},
            motor_frictionloss_nm={name: float(model.dof_frictionloss[dof]) for name, dof in dofs.items()},
            geom_solref=model.geom_solref.copy(),
            geom_type=model.geom_type.copy(),
            physics_dt_s=env.physics_dt,
            policy_dt_s=env.CTRL_DT,
            integral_dt_s=env.integral_dt,
            policy_decimation=env.decimation,
            integral_decimation=env.integral_decimation,
            kp=env.kp.copy(),
            kd=env.kd.copy(),
            integral_gain_nm_per_rad=env.integral.gain_nm_per_rad,
            effort_limits_nm=env._limits.copy(),
        ),
        material_applications=[],
    ))


def _apply_profile(env, profile):
    """Only the predeclared fields; constructor has already configured native motors."""
    model = env.model
    if not np.isclose(env.physics_dt, 1 / 1200, rtol=0, atol=1e-15):
        raise ValueError("Engine consistency profiles require unchanged 1200-Hz physics/PD")
    if profile in ("rear_near_hard", "steer_near_hard", "both_near_hard"):
        for name in PROFILES[profile]["joints"]:
            dof = int(model.jnt_dofadr[model.joint(name).id])
            model.dof_solimp[dof, 0] = 0.9999
    elif profile == "noslip_all":
        model.opt.noslip_iterations = 10
        model.opt.noslip_tolerance = 1e-10
    elif profile in ("implicitfast", "implicit"):
        model.opt.integrator = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                                "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT}[profile]
    elif profile in ("solver_cg", "solver_pgs"):
        model.opt.solver = {"solver_cg": mujoco.mjtSolver.mjSOL_CG,
                            "solver_pgs": mujoco.mjtSolver.mjSOL_PGS}[profile]
    elif profile in ("newton_iterations4", "newton_iterations16"):
        model.opt.iterations = PROFILES[profile]["iterations"]
    elif profile == "contact_tau_020":
        model.geom_solref[:, 0] = 0.02
    elif profile == "contact_ratio_100":
        model.geom_solref[:, 1] = 1.0


@contextmanager
def patched_v2_environment(profile="baseline"):
    """Yield per-environment configuration records, restoring patches on all exits.

    Cylinder substitutes only the native loader's input asset, so the evaluator's
    first model and every ViewerEnvGroup template use the standalone variant.
    Dynamic friction reuses native draws after EACH _apply_dr_episode; sampled
    static/dynamic metadata remains intact and actual application is explicit.
    Contexts are sequential process-local diagnostics, not concurrent-safe hooks.
    """
    from newbike_mujoco_v2.env import BikeBalanceEnv
    from newbike_mujoco_v2 import model as model_module

    if profile not in PROFILES:
        raise ValueError(f"Unknown engine profile {profile!r}")
    original_init = BikeBalanceEnv.__init__
    original_dr = BikeBalanceEnv._apply_dr_episode
    original_loader = model_module.load_trackstand_model
    signature = inspect.signature(original_init)
    configurations = []
    records_by_env = {}

    @wraps(original_loader)
    def loader(path, physics_hz=None):
        return original_loader(CYLINDER_MJCF, physics_hz=physics_hz)

    @wraps(original_init)
    def init(env, *args, **kwargs):
        if profile == "velocity_none":
            bound = signature.bind(env, *args, **kwargs)
            bound.arguments["velocity_limit_mode"] = "none"
            original_init(*bound.args, **bound.kwargs)
        else:
            original_init(env, *args, **kwargs)
        _apply_profile(env, profile)
        record = _configuration(env, profile, len(configurations))
        records_by_env[env] = record
        configurations.append(record)

    @wraps(original_dr)
    def apply_dr(env):
        original_dr(env)
        if profile == "dynamic_friction_proxy" and env.dr is not None:
            # Native method already selected all buckets and consumed all draws.
            # Geom friction does not require a second setConst/forward/solver call.
            env.model.geom_friction[env._dr_geom_ids, 0] = env.dr["tire_dynamic_friction"]
            env.dr["applied_tire_friction"] = env.dr["tire_dynamic_friction"].copy()
            env.dr["applied_tire_friction_source"] = "sampled_dynamic_proxy"
        record = records_by_env.get(env)
        if record is not None:
            record["material_applications"].append(_serial(dict(
                episode_index=len(record["material_applications"]),
                dr_enabled=env.enable_dr,
                geom_ids=env._dr_geom_ids.copy(),
                bucket_ids=None if env.dr is None else env.dr["bucket_ids"].copy(),
                sampled_static=None if env.dr is None else env.dr["tire_friction"].copy(),
                sampled_dynamic=None if env.dr is None else env.dr["tire_dynamic_friction"].copy(),
                applied_sliding=env.model.geom_friction[env._dr_geom_ids, 0].copy(),
                source="sampled_dynamic_proxy" if profile == "dynamic_friction_proxy" and env.dr is not None
                else "sampled_static" if env.dr is not None else "nominal",
            )))

    BikeBalanceEnv.__init__ = init
    BikeBalanceEnv._apply_dr_episode = apply_dr
    if profile == "cylinder":
        model_module.load_trackstand_model = loader
    try:
        yield configurations
    finally:
        BikeBalanceEnv.__init__ = original_init
        BikeBalanceEnv._apply_dr_episode = original_dr
        model_module.load_trackstand_model = original_loader
