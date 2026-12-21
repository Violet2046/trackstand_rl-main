"""Check installed v3 entry points/assets and the shared hardware configuration."""

import ast
from pathlib import Path
import runpy

import yaml


PACKAGE = Path(__file__).parents[1]
MODEL = "trackstand_rl_v2_rsl_2026-12-22_02-29-53_odom45_b_model_21447.onnx"
SIDECAR = MODEL.replace(".onnx", ".contract.json")
# The v3 contract changes exactly these two values relative to the v1 config.
EXPECTED_CHANGES = {
    "trackstand_motor_io_v3": {"steering_limit_rad": 0.7854},
    "trackstand_policy_controller_v3": {"max_steering_target_rad": 0.7854},
}


def test_v3_entry_points_and_model_sidecar_are_packaged(monkeypatch):
    import setuptools
    configuration = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: configuration.update(kwargs))
    monkeypatch.chdir(PACKAGE)
    runpy.run_path(str(PACKAGE / "setup.py"))
    entries = configuration["entry_points"]["console_scripts"]
    for name in ("motor_mit_io_v3", "policy_controller_v3"):
        assert f"{name} = trackstand_deploy.{name}:main" in entries
        tree = ast.parse((PACKAGE / "trackstand_deploy" / f"{name}.py").read_text())
        assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)
    packaged = {Path(file).name for _, files in configuration["data_files"] for file in files}
    assert {"params_v3.yaml", "trackstand_v3.launch.py", MODEL, SIDECAR} <= packaged


def test_v3_preserves_hardware_and_changes_only_the_two_contract_limits():
    old = yaml.safe_load((PACKAGE / "config/params.yaml").read_text())
    new = yaml.safe_load((PACKAGE / "config/params_v3.yaml").read_text())
    for name in ("trackstand_imu_publisher", "trackstand_rc_kickstand", "trackstand_kickstand_driver"):
        assert old[name] == new[name]
    pairs = {"trackstand_motor_io_v3": "trackstand_motor_io",
             "trackstand_policy_controller_v3": "trackstand_policy_controller"}
    for current_name, previous_name in pairs.items():
        previous = old[previous_name]["ros__parameters"]
        current = new[current_name]["ros__parameters"]
        for key in previous.keys() & current.keys():
            if key in EXPECTED_CHANGES[current_name]:
                assert current[key] == EXPECTED_CHANGES[current_name][key]
            else:
                assert current[key] == previous[key], key
        assert EXPECTED_CHANGES[current_name].keys() <= current.keys()
    launch = (PACKAGE / "launch/trackstand_v3.launch.py").read_text()
    assert '"params_v3.yaml"' in launch
    for executable, name in (("motor_mit_io_v3", "trackstand_motor_io_v3"),
                             ("policy_controller_v3", "trackstand_policy_controller_v3")):
        assert f'node("{executable}", "{name}")' in launch and name in new
