"""Simulator-independent SI plan/schema matching the rear hardware characterization."""
from dataclasses import dataclass
import math

CSV_FIELDS = (
    'simulator', 'time_s', 'trial', 'phase', 'phase_elapsed_s',
    'target_velocity_rad_s', 'velocity_rad_s', 'position_rad', 'trial_position_rad',
    'actuator_torque_nm', 'computed_torque_nm', 'integral_torque_nm',
    'integral_error_rad', 'integral_limited_updates', 'passive_torque_nm', 'solver_joint_effort_nm', 'input_velocity_rad_s', 'raw_position_rad',
)


@dataclass(frozen=True)
class Trial:
    trial: int
    kind: str
    target_rad_s: float
    frequency_hz: float
    duration_s: float
    rest_s: float = 2.

    def target(self, elapsed):
        return self.target_rad_s if self.kind == 'hold' else self.target_rad_s * math.sin(
            2 * math.pi * self.frequency_hz * elapsed)


def make_plan(amplitude=4., frequencies=(.5, 1., 2., 5., 10.), sine_duration=10.):
    if not math.isfinite(amplitude) or not 0 < amplitude <= 61.6:
        raise ValueError('sine amplitude must be in (0,61.6] rad/s')
    if not math.isfinite(sine_duration) or sine_duration <= 0:
        raise ValueError('sine duration must be positive')
    if any(not math.isfinite(f) or not 0 < f < 100 for f in frequencies):
        raise ValueError('sine frequencies must be in (0,100) Hz')
    levels = [sign * i / 10 for i in range(1, 301) for sign in (1, -1)]
    holds = [Trial(i, 'hold', target, 0., 5.) for i, target in enumerate(levels, 1)]
    return holds + [Trial(601+i, 'sine', amplitude, f, sine_duration) for i, f in enumerate(frequencies)]
