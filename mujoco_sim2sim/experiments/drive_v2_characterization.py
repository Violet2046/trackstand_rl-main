#!/usr/bin/env python3
"""Fixed-airborne rear-wheel characterization using the native MuJoCo v2 motor model."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'mujoco_sim2sim/src'))
sys.path.insert(0, str(ROOT / 'isaaclab_train/experiments'))
from drive_characterization_common import CSV_FIELDS, make_plan
from newbike_mujoco_v2 import contract as c
from newbike_mujoco_v2.control import VelocityIntegral
from newbike_mujoco_v2.env import BikeBalanceEnv
from newbike_mujoco_v2.model import augment_trackstand_model
import drive_characterization_common as common
import newbike_mujoco_v2.control as native_control
import newbike_mujoco_v2.env as native_env

EXTRA_FIELDS = ('constraint_torque_nm', 'generalized_net_torque_nm', 'contacts', 'velocity_projected')


def fixed_model(path, physics_hz):
    """Remove only the floating-base joint in memory; do not edit the source XML."""
    spec = mujoco.MjSpec.from_file(str(path))
    augment_trackstand_model(spec, path.parent, physics_hz=physics_hz)
    spec.delete(spec.joint('base_free'))
    spec.body('model_root').pos = [0., 0., 1.]
    return spec.compile()


class Fixture:
    def __init__(self, path, physics_hz=1200):
        self.model = fixed_model(path, physics_hz)
        m = self.model
        self.data = mujoco.MjData(m)
        self._steer_jid, self._rear_jid = (m.joint(n).id for n in ('steering_joint', 'rearwheel_joint'))
        self._acts = [m.actuator(n).id for n in ('steering_act', 'drive_act')]
        self._limits = np.array([c.STEER_EFFORT_LIMIT, c.DRIVE_EFFORT_LIMIT])
        # Reuse the current v2 motor setup, independently of its free-base/policy environment.
        BikeBalanceEnv._configure_motors(self)
        self.dofs = [int(m.jnt_dofadr[j]) for j in (self._steer_jid, self._rear_jid)]
        m.dof_damping[self.dofs] = [c.STEER_VISCOUS_FRICTION, c.DRIVE_VISCOUS_FRICTION]
        m.dof_frictionloss[self.dofs] = [c.STEER_FRICTION, c.DRIVE_FRICTION]
        m.jnt_stiffness[[self._steer_jid, self._rear_jid]] = 0.
        self.rear_dof, self.rear_qpos = self.dofs[1], int(m.jnt_qposadr[self._rear_jid])
        self.integral = VelocityIntegral(c.DRIVE_INTEGRAL_GAIN)
        self.controller_stride = round(physics_hz / c.DRIVE_INTEGRAL_RATE_HZ)
        self.target = self.computed = 0.
        self.projected = False
        mujoco.mj_forward(m, self.data)
        self.base_position = self.data.body('base_link').xpos.copy()
        self.base_rotation = self.data.body('base_link').xmat.copy()

    def control(self, trial, phase_step, enabled):
        d = self.data
        self.input_velocity = float(d.qvel[self.rear_dof])
        if enabled:
            if phase_step % self.controller_stride == 0:
                self.target = trial.target(phase_step * self.model.opt.timestep)
                self.integral.update(self.target - d.qvel[self.rear_dof],
                                     1. / c.DRIVE_INTEGRAL_RATE_HZ, c.DRIVE_KD, c.DRIVE_EFFORT_LIMIT)
            self.computed = c.DRIVE_KD * (self.target - d.qvel[self.rear_dof]) + self.integral.torque_nm
            d.ctrl[self._acts[1]] = np.clip(self.computed, -c.DRIVE_EFFORT_LIMIT, c.DRIVE_EFFORT_LIMIT)
        else:
            self.target = self.computed = 0.
            d.ctrl[self._acts[1]] = 0.
        d.ctrl[self._acts[0]] = 0.  # Steering is never actively controlled.
        # Refresh this boundary's force calculation; mj_step uses it for the next interval.
        mujoco.mj_forward(self.model, d)

    def advance(self):
        mujoco.mj_step(self.model, self.data)
        before = self.data.qvel[self.dofs].copy()
        # Native v2's explicitly labelled velocity-limit projection approximation.
        self.data.qvel[self.dofs] = np.clip(before, [-c.STEER_SPEED_LIMIT, -c.DRIVE_SPEED_LIMIT],
                                          [c.STEER_SPEED_LIMIT, c.DRIVE_SPEED_LIMIT])
        self.projected = bool(np.any(self.data.qvel[self.dofs] != before))

    def sample(self, trial, phase, phase_step, trial_origin):
        d, j = self.data, self.rear_dof
        position = float(d.qpos[self.rear_qpos])
        return dict(simulator='mujoco', time_s=float(d.time), trial=trial.trial, phase=phase,
                    phase_elapsed_s=(phase_step+1)*self.model.opt.timestep,
                    target_velocity_rad_s=self.target if phase != 'disabled_rest' else None,
                    velocity_rad_s=float(d.qvel[j]), position_rad=position,
                    input_velocity_rad_s=self.input_velocity, raw_position_rad=position,
                    trial_position_rad=position-trial_origin,
                    actuator_torque_nm=float(d.qfrc_actuator[j]), computed_torque_nm=self.computed,
                    integral_torque_nm=self.integral.torque_nm, integral_error_rad=self.integral.error_rad,
                    integral_limited_updates=self.integral.limited_updates,
                    passive_torque_nm=float(d.qfrc_passive[j]), solver_joint_effort_nm=None,
                    constraint_torque_nm=float(d.qfrc_constraint[j]),
                    generalized_net_torque_nm=float(d.qfrc_smooth[j] + d.qfrc_constraint[j]),
                    contacts=int(d.ncon), velocity_projected=self.projected)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mjcf', type=Path, default=c.DEFAULT_MJCF)
    p.add_argument('--physics-hz', type=int, default=1200)
    p.add_argument('--log-hz', type=int, default=None, help='Default: every physics step; 200 reduces CSV size')
    p.add_argument('--amplitude', type=float, default=4.)
    p.add_argument('--frequencies', type=float, nargs='+', default=[.5, 1., 2., 5., 10.])
    p.add_argument('--sine-duration', type=float, default=10.)
    p.add_argument('--start-trial', type=int, default=1, help='One-based trial ID; subset runs start from rest')
    p.add_argument('--max-trials', type=int, help='Run only this many selected trials for a smoke test')
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args(argv)
    c.physics_timing(a.physics_hz)
    if a.log_hz is None:
        a.log_hz = a.physics_hz
    if a.log_hz <= 0 or a.physics_hz % a.log_hz:
        p.error('--log-hz must be positive and divide --physics-hz')
    if not np.isfinite(a.amplitude) or not 0 < a.amplitude <= c.DRIVE_SCALE:
        p.error('--amplitude must be finite and in (0,61.6] rad/s')
    if not np.isfinite(a.sine_duration) or a.sine_duration <= 0:
        p.error('--sine-duration must be finite and positive')
    if any(not np.isfinite(f) or not 0 < f < 100 for f in a.frequencies):
        p.error('sine frequencies must be finite and in (0,100) Hz')
    if a.start_trial < 1 or (a.max_trials is not None and a.max_trials < 1):
        p.error('trial selection must be positive')
    a.mjcf = a.mjcf.resolve()
    a.output = (a.output or HERE/'logs'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_drive_v2_characterization.csv').resolve()
    return a


def main(argv=None):
    args = parse_args(argv)
    plan = make_plan(args.amplitude, args.frequencies, args.sine_duration)
    plan = plan[args.start_trial-1:]
    if args.max_trials:
        plan = plan[:args.max_trials]
    if not plan:
        raise ValueError('trial selection is empty')
    for trial in plan:
        for duration in (trial.duration_s, trial.rest_s):
            if not np.isclose(duration*args.physics_hz, round(duration*args.physics_hz), rtol=0., atol=1e-8):
                raise ValueError('phase duration must contain a whole number of physics steps')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = args.output.with_suffix('.json')
    plan_path = args.output.with_name(args.output.stem+'_plan.csv')
    if args.output.suffix != '.csv' or any(p.exists() for p in (args.output, meta, plan_path)):
        raise ValueError('choose an unused .csv output path')
    fixture = Fixture(args.mjcf, args.physics_hz)
    model, data = fixture.model, fixture.data
    summary = dict(schema='sim_drive_v2_characterization_v1', simulator='mujoco', completed=False,
                   physics_hz=args.physics_hz, target_hz=200, integral_hz=200, proportional_hz=args.physics_hz,
                   log_hz=args.log_hz, dr=False, controller='native v2 PI; no MIT codec quantization',
                   sample_alignment='time/state at physics-step end; target and force fields describe the preceding integration interval',
                   actuator_torque_definition='qfrc_actuator from completed mj_step; joint gear=1; compare with current-derived motor torque',
                   passive_torque_definition='qfrc_passive (viscous); frictionloss lives in qfrc_constraint',
                   net_torque_definition='qfrc_smooth + qfrc_constraint = generalized M*qacc, not shaft torque',
                   hardware_only_fields='Current, raw CAN, firmware status and temperature unavailable, not fabricated',
                   fixture='model_root free joint removed in memory, translated to z=1m; rear hinge retained',
                   effort_limit_nm=c.DRIVE_EFFORT_LIMIT, kp=c.DRIVE_KP, kd=c.DRIVE_KD,
                   ki=c.DRIVE_INTEGRAL_GAIN, friction_nm=c.DRIVE_FRICTION,
                   viscous_friction_nm_s_per_rad=c.DRIVE_VISCOUS_FRICTION,
                   total_mass_kg=float(model.body_mass.sum()),
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   dependency_sha256={str(Path(mod.__file__).relative_to(ROOT)): hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                                      for mod in (common, c, native_control, native_env)},
                   model_sha256=hashlib.sha256(args.mjcf.read_bytes()).hexdigest(),
                   mjcf=str(args.mjcf), mujoco_version=mujoco.__version__, plan=[asdict(t) for t in plan],
                   selected_plan_starts_from_rest=True,
                   samples=0, physics_steps=0, max_contacts=0, max_base_displacement_m=0.,
                   max_base_rotation_matrix_change=0., max_disabled_actuator_torque_nm=0.,
                   max_abs_actuator_torque_nm=0., max_abs_velocity_rad_s=0.)
    meta.write_text(json.dumps(summary, indent=2)+'\n')
    with plan_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=asdict(plan[0]))
        writer.writeheader()
        writer.writerows(asdict(t) for t in plan)
    print(f'MuJoCo fixed-airborne rear: {len(plan)} trials, {sum(t.duration_s+t.rest_s for t in plan):g} simulated s; CSV: {args.output}')
    try:
        with args.output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS+EXTRA_FIELDS)
            writer.writeheader()
            for trial in plan:
                origin = float(data.qpos[fixture.rear_qpos])
                fixture.integral.reset()
                for phase, duration, enabled in ((trial.kind, trial.duration_s, True), ('disabled_rest', trial.rest_s, False)):
                    if not enabled:
                        fixture.integral.reset()
                    for step in range(round(duration*args.physics_hz)):
                        fixture.control(trial, step, enabled)
                        summary['max_abs_actuator_torque_nm'] = max(summary['max_abs_actuator_torque_nm'], abs(float(data.qfrc_actuator[fixture.rear_dof])))
                        summary['max_abs_velocity_rad_s'] = max(summary['max_abs_velocity_rad_s'], abs(float(data.qvel[fixture.rear_dof])))
                        summary['max_contacts'] = max(summary['max_contacts'], int(data.ncon))
                        summary['max_base_displacement_m'] = max(summary['max_base_displacement_m'], float(np.linalg.norm(data.body('base_link').xpos-fixture.base_position)))
                        summary['max_base_rotation_matrix_change'] = max(summary['max_base_rotation_matrix_change'], float(np.max(np.abs(data.body('base_link').xmat-fixture.base_rotation))))
                        if not enabled:
                            summary['max_disabled_actuator_torque_nm'] = max(summary['max_disabled_actuator_torque_nm'], abs(float(data.qfrc_actuator[fixture.rear_dof])))
                        fixture.advance()
                        summary['physics_steps'] += 1
                        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                            raise RuntimeError('nonfinite simulation state')
                        if (step+1) % (args.physics_hz//args.log_hz) == 0 or step+1 == round(duration*args.physics_hz):
                            writer.writerow(fixture.sample(trial, phase, step, origin))
                            summary['samples'] += 1
                stream.flush()
                print(f'Trial {trial.trial}: {trial.kind} {trial.target_rad_s:g} rad/s complete', flush=True)
        summary['completed'] = True
    finally:
        summary['simulation_time_s'] = float(data.time)
        summary['final_position_rad'] = float(data.qpos[fixture.rear_qpos])
        summary['final_velocity_rad_s'] = float(data.qvel[fixture.rear_dof])
        meta.write_text(json.dumps(summary, indent=2)+'\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
