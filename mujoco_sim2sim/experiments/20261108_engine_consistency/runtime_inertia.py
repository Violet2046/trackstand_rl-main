"""Isolated nominal/runtime full-tensor inertia sensitivity cases for native v2.

The measured nominal-equivalent tensor is not identified real-bike inertia and
does not establish a cause of the Isaac reset difference. No frozen helper,
production model, mass, CoM, controller, collision, clock or RNG law is edited.
"""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = Path(__file__).with_name("runtime_inertia_inputs.json")
INPUT_SHA256 = "6a5b4105ffc8596ab470bb23c68780b3c34bc232a8da033c705f65437a1388c7"
PROFILES = {
    "baseline": {"intervention": "unchanged native v2"},
    "isaac_nominal_inertia": {
        "intervention": "full COM inertia tensor only, from captured Isaac native before_reset tensor",
        "measurement": "env0 native nominal full tensor at COM in rigid-body-prim frame",
        "units": "kg m^2",
        "input_sha256": INPUT_SHA256,
        "mass_com_geometry_controller_clocks": "unchanged native MuJoCo v2",
        "dr_scaling": "existing native per-body episode mass draws scale new principal moments",
    },
    "isaac_runtime_inertia": {
        "intervention": "full COM inertia tensor only, from captured Isaac post-DR body-frame tensor / mass ratio",
        "measurement": "64 environments from one seed42 native reset; mean nominal-equivalent tensor",
        "units": "kg m^2",
        "input_sha256": INPUT_SHA256,
        "mass_com_geometry_controller_clocks": "unchanged native MuJoCo v2",
        "dr_scaling": "existing native per-body episode mass draws scale new principal moments",
    },
}


def _serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serial(item) for item in value]
    return value


def load_inputs():
    """Require the frozen scientific input identities used for this candidate."""
    if hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("Runtime-inertia input file differs from the frozen candidate")
    inputs = json.loads(INPUT_PATH.read_text())
    for relative, expected in inputs["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime-inertia scientific source changed: {relative}")
    return inputs


def rotation_from_wxyz(quaternion):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quaternion, dtype=float))
    return rotation.reshape(3, 3)


def body_tensor_cad(model, body_id):
    """Full inertia at COM in CAD body-local coordinates, in kg m^2."""
    rotation = rotation_from_wxyz(model.body_iquat[body_id])
    return (rotation * model.body_inertia[body_id]) @ rotation.T


def principal_axes(tensor):
    """Symmetrize recorded roundoff and return positive moments + proper basis.

    Eigenvectors are columns mapping principal axes to CAD coordinates. Their
    signs are canonicalized before correcting handedness; quaternion is wxyz.
    Symmetrization is recorded separately, not an arbitrary diagonal scaling.
    """
    tensor = np.asarray(tensor, dtype=float)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError("Expected one finite full 3x3 inertia tensor")
    symmetric = (tensor + tensor.T) * 0.5
    moments, basis = np.linalg.eigh(symmetric)
    if np.any(moments <= 0) or moments[-1] > moments[0] + moments[1]:
        raise ValueError("Inertia must have positive principal moments satisfying the triangle inequality")
    for column in range(3):
        pivot = np.argmax(np.abs(basis[:, column]))
        if basis[pivot, column] < 0:
            basis[:, column] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, basis.ravel())
    if quaternion[0] < 0:
        quaternion *= -1
    return moments, quaternion, basis


def apply_inertia_profile(env, inputs, profile):
    """Convert audited zero-pose body frames, update native DR nominal snapshot."""
    if not np.isclose(env.physics_dt, 1 / 1200, rtol=0, atol=1e-15):
        raise ValueError("Runtime-inertia comparison requires unchanged 1200-Hz physics/PD")
    model = env.model
    reference = mujoco.MjData(model)
    mujoco.mj_kinematics(model, reference)
    configurations = []
    for body in inputs["bodies"]:
        body_id = model.body(body["cad_body"]).id
        cad_to_world = np.asarray(body["zero_pose_cad_to_world"])
        usd_to_world = np.asarray(body["zero_pose_usd_to_world"])
        if not np.allclose(reference.xmat[body_id].reshape(3, 3), cad_to_world, rtol=0, atol=1e-14):
            raise ValueError(f"CAD zero-pose rotation differs from audited mapping: {body['cad_body']}")
        cad_from_usd = cad_to_world.T @ usd_to_world
        source = "nominal_equivalent_mean_kg_m2" if profile == "isaac_runtime_inertia" else "native_nominal_body_tensor_kg_m2"
        observed = np.asarray(body[source])
        symmetric = (observed + observed.T) * 0.5
        tensor_cad = cad_from_usd @ symmetric @ cad_from_usd.T
        moments, quaternion, basis = principal_axes(tensor_cad)
        original = body_tensor_cad(model, body_id)
        model.body_inertia[body_id] = moments
        model.body_iquat[body_id] = quaternion
        configurations.append(_serial(dict(
            usd_body=body["usd_body"], cad_body=body["cad_body"], body_id=body_id, tensor_source=source,
            cad_from_usd=cad_from_usd, original_tensor_cad_kg_m2=original,
            measured_tensor_usd_kg_m2=observed, symmetric_tensor_usd_kg_m2=symmetric,
            symmetrization_max_abs_kg_m2=float(np.abs(symmetric - observed).max()),
            observed64_max_abs_deviation_from_mean_kg_m2=body["max_abs_deviation_from_mean_kg_m2"],
            observed64_max_abs_pairwise_spread_kg_m2=body["max_abs_pairwise_spread_kg_m2"],
            tensor_cad_kg_m2=tensor_cad, principal_moments_kg_m2=moments,
            principal_to_cad_basis=basis, principal_basis_det=float(np.linalg.det(basis)),
            principal_to_cad_quaternion_wxyz=quaternion,
            reconstruction_max_abs_kg_m2=float(np.abs(body_tensor_cad(model, body_id) - tensor_cad).max()),
            retained_mass_kg=float(model.body_mass[body_id]), retained_com_cad_m=model.body_ipos[body_id].copy(),
        )))
    # Recompute the inertia-derived MuJoCo reference caches, without a solver call
    # or a random draw. Native reset performs its usual setConst after DR later.
    mujoco.mj_setConst(model, env.data)
    env.refresh_dr_nominal()
    return configurations


def _inertia_assignment(env, inputs, index):
    """An assignment is not assumed to have been used by an evaluator rollout.

    Native evaluator resets after the final episode quota too. Analysts correlate
    this assignment index to native completed episodes; the last may be unused.
    """
    return _serial(dict(
        assignment_index=index,
        usage="reset assignment only; correlate with episode records to determine use",
        sampled_mass_scale=None if env.dr is None else env.dr["mass_scale"].copy(),
        bodies=[dict(
            cad_body=body["cad_body"],
            mass_kg=float(env.model.body_mass[env.model.body(body["cad_body"]).id]),
            principal_moments_kg_m2=env.model.body_inertia[env.model.body(body["cad_body"]).id].copy(),
            principal_quaternion_wxyz=env.model.body_iquat[env.model.body(body["cad_body"]).id].copy(),
            tensor_cad_kg_m2=body_tensor_cad(env.model, env.model.body(body["cad_body"]).id),
        ) for body in inputs["bodies"]],
    ))


@contextmanager
def patched_v2_environment(profile="isaac_runtime_inertia"):
    """Same analyst API as frozen profiles, with a separate candidate identity.

    Patches only constructor and native DR wrapper in the current process. Enter
    before first construction and keep contexts sequential. No frozen module is
    imported or changed. ViewerEnvGroup copies retain new inertial quaternions;
    each constructor reapplies the same nominal tensor before its own DR draws.
    """
    from newbike_mujoco_v2.env import BikeBalanceEnv

    if profile not in PROFILES:
        raise ValueError(f"Unknown runtime-inertia profile {profile!r}")
    inputs = load_inputs()
    original_init = BikeBalanceEnv.__init__
    original_dr = BikeBalanceEnv._apply_dr_episode
    configurations, by_env = [], {}

    @wraps(original_init)
    def init(env, *args, **kwargs):
        original_init(env, *args, **kwargs)
        if not np.isclose(env.physics_dt, 1 / 1200, rtol=0, atol=1e-15):
            raise ValueError("Runtime-inertia comparison requires unchanged 1200-Hz physics/PD")
        bodies = apply_inertia_profile(env, inputs, profile) if profile != "baseline" else []
        record = dict(env_index=len(configurations), profile=profile,
                      declared_intervention=PROFILES[profile].copy(), bodies=bodies,
                      clocks=dict(physics_dt_s=env.physics_dt, policy_dt_s=env.CTRL_DT,
                                  integral_dt_s=env.integral_dt, policy_decimation=env.decimation,
                                  integral_decimation=env.integral_decimation),
                      inertia_applications=[])
        configurations.append(record)
        by_env[env] = record

    @wraps(original_dr)
    def apply_dr(env):
        original_dr(env)
        record = by_env.get(env)
        if record is not None:
            record["inertia_applications"].append(
                _inertia_assignment(env, inputs, len(record["inertia_applications"]))
            )

    BikeBalanceEnv.__init__ = init
    BikeBalanceEnv._apply_dr_episode = apply_dr
    try:
        yield configurations
    finally:
        BikeBalanceEnv.__init__ = original_init
        BikeBalanceEnv._apply_dr_episode = original_dr
