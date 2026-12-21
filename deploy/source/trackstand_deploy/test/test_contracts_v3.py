"""Pure v3 16-channel observation, estimator, action and manifest contract checks."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from trackstand_deploy import contracts_v3 as v3

MODELS = Path(__file__).parents[1] / "models"
BUNDLED_MODEL = MODELS / "trackstand_rl_v2_rsl_2026-12-22_02-29-53_odom45_b_model_21447.onnx"


def identity_quat():
    return np.array([0.0, 0.0, 0.0, 1.0])


def yaw_quat(yaw_rad):
    half = yaw_rad / 2.0
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)])


def test_observation_names_are_the_sixteen_training_channels():
    assert v3.OBSERVATION_SIZE == 16
    assert v3.OBSERVATION_NAMES == (
        "gravity_y", "gravity_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
        "lin_vel_x", "lin_vel_y", "offset_x", "offset_y",
        "steering_pos", "drive_pos", "steering_vel", "drive_vel", "sin_steer", "cos_steer",
        "heading",
    )


def test_action_units_are_45deg_steering_and_rear_torque():
    assert v3.scale_policy_action_v3(np.array([1.0, -1.0], dtype=np.float32)) == pytest.approx((0.7854, -6.28))
    assert v3.scale_policy_action_v3(np.array([0.0, 0.0], dtype=np.float32)) == (0.0, 0.0)
    assert v3.scale_policy_action_v3(np.array([0.5, 0.25], dtype=np.float32)) == pytest.approx((0.3927, 1.57))
    for bad in ([1.001, 0], [0, float("nan")], [0], [0, 0, 0]):
        with pytest.raises(ValueError):
            v3.scale_policy_action_v3(bad)
    with pytest.raises(ValueError):
        v3.scale_policy_action_v3(np.array([1.0, 0.0], dtype=np.float32), 1.57)


def test_observation_assembly_uses_the_training_order_and_scales():
    observation = v3.build_observation_v3(
        identity_quat(), np.array([0.1, 0.2, 0.3]),
        steering_position_rad=0.4, rear_wheel_position_rad=0.5,
        steering_velocity_rad_s=0.6, rear_wheel_velocity_rad_s=0.7,
        heading_rad=0.8,
        linear_velocity_body_m_s=np.array([0.25, -0.125]),
        offset_m=np.array([0.05, -0.02]),
    )
    assert observation.shape == (16,) and observation.dtype == np.float32
    assert observation[0] == pytest.approx(0.0) and observation[1] == pytest.approx(-1.0)
    np.testing.assert_allclose(observation[2:5], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(observation[5:7], [0.25 * 20.0, -0.125 * 20.0], atol=1e-5)
    np.testing.assert_allclose(observation[7:9], [0.05 * 10.0, -0.02 * 10.0], atol=1e-5)
    np.testing.assert_allclose(observation[9:13], [0.4, 0.5, 0.6, 0.7], atol=1e-6)
    np.testing.assert_allclose(observation[13:15], [math.sin(0.4), math.cos(0.4)], atol=1e-6)
    assert observation[15] == pytest.approx(0.8, abs=1e-6)


def test_observation_repairs_non_finite_values_and_wraps_heading():
    observation = v3.build_observation_v3(
        identity_quat(), np.array([np.nan, 0.0, 0.0]), float("nan"), 0.0, 0.0, 0.0,
        heading_rad=3.0 * math.pi, linear_velocity_body_m_s=np.array([0.0, np.inf]),
        offset_m=np.array([0.0, 0.0]),
    )
    assert np.all(np.isfinite(observation))
    assert abs(abs(float(observation[15])) - math.pi) < 1e-5


def test_estimator_latches_spawn_yaw_and_wraps_relative_heading():
    estimator = v3.V3ObservationEstimator()
    estimator.reset(yaw_quat(0.5), 10.0)
    assert estimator.heading(yaw_quat(0.5)) == pytest.approx(0.0)
    assert estimator.heading(yaw_quat(0.6)) == pytest.approx(0.1, abs=1e-6)
    assert estimator.heading(yaw_quat(0.5 - 2.9)) == pytest.approx((-2.9 + math.pi) % (2 * math.pi) - math.pi)


def test_estimator_filters_wheel_speed_and_dead_reckons_displacement():
    estimator = v3.V3ObservationEstimator()
    estimator.reset(identity_quat(), 0.0)
    estimator.update(identity_quat(), 10.0, 0.02)
    first = estimator.linear_velocity_body_m_s
    assert first[1] == 0.0 and first[0] > 0.0
    # One 20 ms sample of a 50 ms first-order filter reaches 20/70 of the target.
    target = 10.0 * v3.WHEEL_ROLLING_RADIUS_M * v3.DEFAULT_VELOCITY_GAIN
    assert first[0] == pytest.approx(0.02 / (0.05 + 0.02) * target, rel=1e-6)
    for step in range(1, 50):
        estimator.update(identity_quat(), 10.0, step * 0.02)
    assert estimator.linear_velocity_body_m_s[0] == pytest.approx(target, rel=0.02)
    assert estimator.offset_m[0] > 0.0 and estimator.offset_m[1] == pytest.approx(0.0, abs=1e-9)


def test_estimator_rotates_odometry_by_the_imu_heading():
    estimator = v3.V3ObservationEstimator(velocity_filter_tau_s=0.0)
    estimator.reset(identity_quat(), 0.0)
    quarter_turn = yaw_quat(math.pi / 2.0)
    for step in range(1, 51):
        estimator.update(quarter_turn, 10.0, step * 0.02)
    assert estimator.offset_m[0] == pytest.approx(0.0, abs=1e-6)
    assert estimator.offset_m[1] > 0.0


def test_estimator_rejects_backwards_time_and_unset_state():
    estimator = v3.V3ObservationEstimator()
    with pytest.raises(ValueError):
        estimator.update(identity_quat(), 0.0, 0.02)
    with pytest.raises(ValueError):
        estimator.heading(identity_quat())
    estimator.reset(identity_quat(), 1.0)
    with pytest.raises(ValueError, match="backwards"):
        estimator.update(identity_quat(), 0.0, 0.5)
    with pytest.raises(ValueError):
        estimator.update(identity_quat(), float("nan"), 1.1)
    with pytest.raises(ValueError):
        v3.V3ObservationEstimator(wheel_radius_m=0.0)
    with pytest.raises(ValueError):
        v3.V3ObservationEstimator(velocity_filter_tau_s=-0.1)


def test_bundled_v3_model_has_a_verified_sidecar_and_real_bounded_inference():
    from trackstand_deploy.policy import OnnxPolicy

    manifest = v3.validate_policy_manifest_v3(BUNDLED_MODEL)
    assert manifest["task"] == "Trackstand-Balance-v2"
    assert manifest["drive_action"] == "torque"
    assert manifest["policy_sha256"] == hashlib.sha256(BUNDLED_MODEL.read_bytes()).hexdigest()
    actor = OnnxPolicy(str(BUNDLED_MODEL), observation_size=v3.OBSERVATION_SIZE)
    for magnitude in (0, 1, 10, 100):
        action = actor.act(np.full(16, magnitude, dtype=np.float32))
        assert action.shape == (2,) and np.isfinite(action).all() and (abs(action) <= 1).all()


def test_manifest_rejects_eleven_channel_or_velocity_actors(tmp_path):
    model = tmp_path / "actor.onnx"
    model.write_bytes(b"placeholder")
    sidecar = model.with_suffix(".contract.json")
    good = {
        "task": "Trackstand-Balance-v2", "drive_action": "torque",
        "observations": list(v3.OBSERVATION_NAMES),
        "steering_action_scale_rad": 0.7854, "steering_velocity_limit_rad_s": 23.9,
        "drive_torque_scale_nm": 6.28, "drive_effort_limit_nm": 6.28,
        "linear_velocity_scale": 20.0, "displacement_scale": 10.0,
        "scales_baked_into_onnx": False,
        "policy_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    sidecar.write_text(json.dumps(good))
    assert v3.validate_policy_manifest_v3(model)["drive_action"] == "torque"

    for field, value in (("drive_action", "velocity"), ("task", "Trackstand-Balance-v1"),
                         ("observations", v3.OBSERVATION_NAMES[:11]), ("policy_sha256", "0" * 64),
                         ("scales_baked_into_onnx", True), ("steering_action_scale_rad", 1.57)):
        sidecar.write_text(json.dumps({**good, field: value}))
        with pytest.raises(ValueError):
            v3.validate_policy_manifest_v3(model)

    sidecar.unlink()
    with pytest.raises(ValueError, match="sidecar"):
        v3.validate_policy_manifest_v3(model)
