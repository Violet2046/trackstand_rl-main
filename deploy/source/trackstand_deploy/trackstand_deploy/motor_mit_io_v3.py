"""V3: the v1 MIT-steering / C0-rear-torque backend under the v3 contract.

The 16-channel policy drives the rear wheel by torque exactly as v1 does, so this
node is the proven v1 motor law with its own node name, command topic, control
telemetry label, 45-degree steering limit and status fields.
"""

from .contracts_v3 import (
    COMMAND_TOPIC, DRIVE_ACTION_SCALE_NM, STEERING_ACTION_SCALE_RAD,
    STEERING_KD_NM_S_PER_RAD, STEERING_KP_NM_PER_RAD, TASK,
)
from .motor_mit_io import MotorMitIo


class MotorMitIoV3(MotorMitIo):
    _node_name = "trackstand_motor_io_v3"
    _command_topic = COMMAND_TOPIC
    _backend_description = "MIT steering/C0 drive torque (v3 16-channel policy)"
    _control_label = "motor_control_mit_torque_v3"
    _parameter_defaults = {
        **MotorMitIo._parameter_defaults,
        # The v3 task limits the bar to +-45 deg; a wider motor-side clip would let a
        # bad command exceed the trained steering envelope.
        "steering_limit_rad": STEERING_ACTION_SCALE_RAD,
    }

    def _initialize_backend(self):
        if self._mit_kp != STEERING_KP_NM_PER_RAD or self._mit_kd != STEERING_KD_NM_S_PER_RAD:
            raise ValueError("v3 steering MIT gains must match training: 10 / 0.2")
        if self._steering_limit_rad > STEERING_ACTION_SCALE_RAD:
            raise ValueError("v3 steering limit cannot exceed the 45-degree training limit")
        for motor in (self._steering, self._drive):
            if motor.gear_ratio != 1. or motor.encoder_sign != -1. or motor.torque_sign != -1.:
                raise ValueError("v3 currently supports the tested bicycle's gear=1, feedback/current signs=-1")

    def _status_additions(self):
        return dict(task=TASK, motor_command_topic=COMMAND_TOPIC, drive_action="torque_nm",
                    drive_torque_scale_nm=DRIVE_ACTION_SCALE_NM,
                    steer_mit_kp_nm_per_rad=self._mit_kp, steer_mit_kd_nm_s_per_rad=self._mit_kd,
                    steering_limit_rad=self._steering_limit_rad,
                    mit_total_torque_clamp_verified=False)


def main(args=None) -> None:
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = MotorMitIoV3()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
