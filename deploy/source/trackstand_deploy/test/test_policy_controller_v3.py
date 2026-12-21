"""Exercise the actual v3 policy constructor with ROS stand-ins and the real 16-input ONNX."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def startup(node_module, monkeypatch):
    overrides = {}

    class Node:
        def __init__(self, name):
            self.parameters = {}
            self.descriptors = {}
            self.create_publisher = Mock(side_effect=lambda *args: Mock())
            self.create_subscription = Mock()
            self.create_timer = Mock()
            self.get_logger = Mock(return_value=Mock())

        def declare_parameter(self, name, default, descriptor):
            self.parameters[name] = overrides.get(name, default)
            self.descriptors[name] = descriptor

        def get_parameter(self, name):
            return SimpleNamespace(value=self.parameters[name])

    monkeypatch.setattr(sys.modules["rclpy.node"], "Node", Node)
    monkeypatch.setattr(sys.modules["ament_index_python.packages"], "get_package_share_directory",
                        lambda _: str(Path(__file__).parents[1]))
    module = node_module("policy_controller_v3")
    return module, overrides


def test_v3_constructor_loads_sixteen_channel_actor_and_starts_disabled(startup):
    module, _ = startup
    node = module.PolicyControllerV3()
    assert node.node_name == "trackstand_policy_controller_v3"
    assert node._last_observation.shape == (16,)
    assert node._steering_limiter.limit_rad == pytest.approx(0.7854)
    assert node._max_steering_target_rad == pytest.approx(0.7854)
    assert node._motor_publisher.publish.call_args.args[0].data == [0., 0., 0.]
    assert not node._state_machine.enabled and node._rear_episode_zero_rad is None
    assert all(descriptor.read_only for descriptor in node.descriptors.values())
    subscriptions = {call.args[1]: call.args[3] for call in node.create_subscription.call_args_list}
    assert subscriptions["/trackstand/imu"] == subscriptions["/trackstand/motor_state"] == 1
    assert "/trackstand/motor_status" in subscriptions
    assert "v3_motor_backend_not_ready" in node._readiness_reasons(0.0)


def test_v3_action_scaler_uses_the_45_degree_limit_and_rear_torque(startup):
    module, _ = startup
    node = module.PolicyControllerV3()
    assert node.action_scaler(np.array([1.0, 1.0], dtype=np.float32)) == pytest.approx((0.7854, 6.28))
    assert node.action_scaler(np.array([-1.0, -1.0], dtype=np.float32)) == pytest.approx((-0.7854, -6.28))
    published = node._motor_publisher.publish.call_args.args[0]
    assert published.layout.dim[0].label == module.COMMAND_LABEL


@pytest.mark.parametrize("key,value", [
    ("policy_rate_hz", 100.), ("max_steering_target_rad", 1.57),
    ("max_steering_target_rad", math.pi / 2), ("max_roll_rad", math.nan),
])
def test_v3_rejects_parameters_from_another_contract(startup, key, value):
    module, overrides = startup
    overrides[key] = value
    with pytest.raises(ValueError):
        module.PolicyControllerV3()


def test_v3_wrong_model_checksum_prevents_any_enabled_command(startup):
    module, overrides = startup
    overrides["model_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        module.PolicyControllerV3()


def test_v3_eleven_channel_actor_is_rejected_even_with_a_matching_checksum(startup):
    module, overrides = startup
    overrides["model_path"] = str(Path(__file__).parents[1] / "models" /
                                  "trackstand_rl_v2_rsl_2026-11-02_22-40-01_model_50100.onnx")
    overrides["model_sha256"] = "a43583ec06d3c441d74d93057378fc25d8d79255a4ad312aeca6f59ad1c25c33"
    with pytest.raises(ValueError):
        module.PolicyControllerV3()
