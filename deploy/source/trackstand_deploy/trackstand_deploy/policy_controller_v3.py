"""V3: the 16-channel torque policy on the existing sensor/kickstand state machine."""

import json
import math
import time

import rclpy
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, String

from .contracts import BalanceMode
from .contracts_v3 import (
    COMMAND_LABEL, COMMAND_TOPIC, OBSERVATION_NAMES, OBSERVATION_SIZE,
    STEERING_ACTION_SCALE_RAD, STEERING_KD_NM_S_PER_RAD, STEERING_KP_NM_PER_RAD, TASK,
    V3ObservationEstimator, build_observation_v3, scale_policy_action_v3,
    validate_policy_manifest_v3,
)
from .policy import OnnxPolicy
from .policy_controller import PolicyController

MODEL_FILENAME = "trackstand_rl_v2_rsl_2026-12-22_02-29-53_odom45_b_model_21447.onnx"
MODEL_SHA256 = "f7771013999bc6ffc32ff7110aff9c5aba9512ab591ce2e0cd1ed98e4c75bf78"


class PolicyControllerV3(PolicyController):
    task_name = TASK
    node_name = "trackstand_policy_controller_v3"
    model_filename, model_sha256 = MODEL_FILENAME, MODEL_SHA256
    command_topic = COMMAND_TOPIC
    observation_label = "trackstand_v3:"
    action_scaler = staticmethod(scale_policy_action_v3)
    steering_action_scale_rad = STEERING_ACTION_SCALE_RAD
    observation_names = OBSERVATION_NAMES
    observation_size = OBSERVATION_SIZE

    def __init__(self):
        self._estimator = V3ObservationEstimator()
        self._backend_ready = False
        self._backend_monotonic = 0.0
        super().__init__()
        self.create_subscription(String, "/trackstand/motor_status", self._backend_callback, 1)

    def _backend_callback(self, message):
        """A torque-only policy must never arm on a v2 velocity backend."""
        try:
            status = json.loads(message.data)
            required = {"task": TASK, "drive_action": "torque_nm", "motor_command_topic": COMMAND_TOPIC,
                        "mit_config_ready": True, "fault_latched": False, "mit_restart_required": False}
            gains_rates = {"policy_command_rate_hz": 50.0, "state_query_rate_hz": 100.0,
                           "mit_command_rate_hz": 200.0,
                           "steer_mit_kp_nm_per_rad": STEERING_KP_NM_PER_RAD,
                           "steer_mit_kd_nm_s_per_rad": STEERING_KD_NM_S_PER_RAD,
                           "steering_limit_rad": STEERING_ACTION_SCALE_RAD}
            ready = (all(type(status.get(key)) is type(value) and status[key] == value
                         for key, value in required.items()) and
                     all(math.isclose(float(status.get(key, math.nan)), value, rel_tol=0., abs_tol=1e-9)
                         for key, value in gains_rates.items()))
        except (ValueError, TypeError, AttributeError, OverflowError):
            ready = False
        self._backend_ready, self._backend_monotonic = ready, time.monotonic()
        if not ready and self._state_machine.enabled:
            self._state_machine.mode = BalanceMode.FAULT_LATCHED
            self._policy_fault_reasons = ["v3_motor_backend_not_ready"]
            self._rear_episode_zero_rad = None
            self._publish_motor_command(False, 0., 0.)

    def _readiness_reasons(self, now):
        reasons = super()._readiness_reasons(now)
        if not self._backend_ready:
            reasons.append("v3_motor_backend_not_ready")
        elif not 0 < self._backend_monotonic <= now or now - self._backend_monotonic > self._motor_timeout_s:
            reasons.append("v3_motor_backend_timeout")
        return reasons

    def _begin_episode(self):
        super()._begin_episode()
        if self._world_from_bike is not None:
            self._estimator.reset(self._world_from_bike, time.monotonic())

    def _build_observation(self):
        """16 channels: v1's eleven plus estimated velocity, displacement and heading."""
        assert self._world_from_bike is not None
        assert self._body_rate_rad_s is not None
        assert self._motor_state is not None
        assert self._rear_episode_zero_rad is not None
        self._estimator.update(self._world_from_bike, float(self._motor_state[3]), time.monotonic())
        return build_observation_v3(
            self._world_from_bike, self._body_rate_rad_s,
            steering_position_rad=self._motor_state[0],
            rear_wheel_position_rad=self._motor_state[1] - self._rear_episode_zero_rad,
            steering_velocity_rad_s=self._motor_state[2], rear_wheel_velocity_rad_s=self._motor_state[3],
            heading_rad=self._estimator.heading(self._world_from_bike),
            linear_velocity_body_m_s=self._estimator.linear_velocity_body_m_s,
            offset_m=self._estimator.offset_m,
        )

    def _load_policy(self, model_path):
        self._policy_manifest = validate_policy_manifest_v3(model_path)
        return OnnxPolicy(model_path, observation_size=OBSERVATION_SIZE)

    def _publish_motor_command(self, enable, steering_target, drive_target):
        message = Float64MultiArray(data=[float(enable), float(steering_target), float(drive_target)])
        message.layout.dim = [MultiArrayDimension(label=COMMAND_LABEL, size=3, stride=3)]
        self._motor_publisher.publish(message)


def main(args=None):
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = PolicyControllerV3()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
