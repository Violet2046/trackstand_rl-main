"""Check action meaning: v1 and v2 Beta checkpoints have identical tensor shapes.

On the torque branch the rear channel is a normalised torque, so the metadata must
prove a pure torque source (zero rear stiffness and damping), not a velocity PI.
"""

import hashlib
import json
import math
from pathlib import Path

from . import contract as c


def validate_policy_contract(policy_path, config_path=None):
    """Read saved Isaac YAML or an explicit JSON sidecar without importing Isaac.

    Metadata establishes the declared training contract, not an independently
    proved relation between an arbitrary export and its training checkpoint.
    A JSON sidecar may bind itself to an export with policy_sha256.
    """
    policy_path = Path(policy_path).resolve()
    if config_path is None:
        candidates = (policy_path.with_suffix(".contract.json"), policy_path.parent / "params/env.yaml")
        config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise ValueError(
            "V2 policy metadata is required: keep adjacent params/env.yaml, provide --policy_config, "
            "or add <policy-stem>.contract.json; matching Beta shapes cannot distinguish v1 torque from v2 torque"
        )
    config_path = Path(config_path).resolve()
    text = config_path.read_text()
    if config_path.suffix.lower() == ".json":
        metadata = json.loads(text)
        if metadata.get("task") != c.TASK or metadata.get("drive_action") != c.DRIVE_ACTION:
            raise ValueError(f"Policy sidecar must declare {c.TASK} and drive_action={c.DRIVE_ACTION}")
        if tuple(metadata.get("observations", ())) != c.OBSERVATIONS:
            raise ValueError("Policy sidecar observation ordering differs from v2")
        values = {"drive_torque_scale_nm": metadata.get("drive_torque_scale_nm"),
                  "drive_effort_limit_nm": metadata.get("drive_effort_limit_nm")}
        expected = (c.DRIVE_SCALE, c.DRIVE_EFFORT_LIMIT)
        supplied_hash = metadata.get("policy_sha256")
        if supplied_hash and hashlib.sha256(policy_path.read_bytes()).hexdigest() != supplied_hash:
            raise ValueError("Policy sidecar SHA256 does not match the loaded policy")
    else:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("Install requirements_v2.txt (PyYAML is needed for saved env.yaml)") from error
        # BaseLoader does not construct Python objects from Isaac's YAML tags.
        metadata = yaml.load(text, Loader=yaml.BaseLoader)
        try:
            action = metadata["actions"]["drive"]
            actuator = metadata["scene"]["robot"]["actuators"]["drive"]
            if not action["class_type"].endswith(":JointEffortAction"):
                raise ValueError(f"Checkpoint's rear action is not a torque channel ({c.DRIVE_ACTION} expected)")
            # Torque only: any rear damping or stiffness would rebuild the velocity loop
            # that this contract exists to remove.
            if not actuator["class_type"].endswith(":IdealPDActuator"):
                raise ValueError("V2 torque expects the rear drive on an IdealPDActuator")
            if float(actuator["stiffness"]) != 0. or float(actuator["damping"]) != 0.:
                raise ValueError("V2 torque expects zero rear stiffness AND zero rear damping")
            # JointEffortActionCfg has no use_default_offset switch; torque must simply be
            # written unscaled and unbiased around zero.
            if "use_default_offset" in action and str(action["use_default_offset"]).lower() != "false":
                raise ValueError("V2 expects the rear torque action with no default offset")
            if float(action["offset"]) != 0.:
                raise ValueError("V2 expects the rear torque action with zero offset")
            # BaseLoader reads an unset clip as the string "null"/"None"; only a real
            # mapping would mean the action was clipped before the actuator.
            clip = action.get("clip")
            if isinstance(clip, dict) and clip:
                raise ValueError("V2 clips the rear torque in the actuator effort limit, not in the action")
            values = {"drive_torque_scale_nm": action["scale"],
                      "drive_effort_limit_nm": actuator["effort_limit"]}
            expected = (c.DRIVE_SCALE, c.DRIVE_EFFORT_LIMIT)
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete saved v2 environment metadata") from error
    try:
        matches = all(math.isclose(float(value), want, rel_tol=0., abs_tol=1e-9)
                      for value, want in zip(values.values(), expected))
    except (TypeError, ValueError):
        matches = False
    if not matches:
        raise ValueError(f"Saved policy's rear torque contract differs from runtime: {values}")
    return {"path": str(config_path), "sha256": hashlib.sha256(text.encode()).hexdigest(), "task": c.TASK,
            "drive_action": c.DRIVE_ACTION}
