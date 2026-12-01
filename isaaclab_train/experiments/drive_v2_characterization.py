#!/usr/bin/env python3
"""Fixed-base airborne rear-wheel v2 characterization, no policy/DR/autoresets.

Default: 600 signed five-second holds, each with two-second disabled coast,
then five bidirectional sines. Native IdealPD P/clip at 1200 Hz, external I and
experiment targets at 200 Hz. No CAN or ROS. --max-trials 2 gives a 14 s smoke.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import inspect
import math
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

from drive_characterization_common import CSV_FIELDS, make_plan
from drive_characterization_buffer import phase_statistics, validation_error, write_phase_rows

TRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=None, help='New output directory')
    p.add_argument('--max-trials', type=int, default=None)
    p.add_argument('--start-trial', type=int, default=1)
    p.add_argument('--amplitude', type=float, default=4.)
    p.add_argument('--frequencies', type=float, nargs='+', default=[.5, 1., 2., 5., 10.])
    p.add_argument('--sine-duration', type=float, default=10.)
    p.add_argument('--log-hz', type=int, default=1200, choices=(100, 200, 1200))
    return p


def main():
    from isaaclab.app import AppLauncher
    p = parser()
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    plan = make_plan(args.amplitude, args.frequencies, args.sine_duration)
    if not 1 <= args.start_trial <= len(plan) or (args.max_trials is not None and args.max_trials <= 0):
        p.error('start-trial must be in the plan; max-trials must be positive')
    plan = plan[args.start_trial-1:]
    if args.max_trials:
        plan = plan[:args.max_trials]
    args.output = args.output or TRAIN/'experiments'/'logs'/f'{datetime.now():%Y%m%d_%H%M%S}_drive_v2_isaac'
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    try:
        run(args, plan, app)
    except BaseException:
        failure = traceback.format_exc()
        (args.output/'failure.txt').write_text(failure)
        print(failure, file=sys.stderr, flush=True)
        raise
    finally:
        app.close()


def run(args, plan, app):
    import torch
    import warp as wp
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationContext
    from source.trackstand_rl.trackstand_rl.tasks.manager_based.trackstand.trackstand_bike.trackstand_rl_env_cfg_v2 import (
        TrackstandRLEnvCfgV2,
    )
    from source.trackstand_rl.trackstand_rl.tasks.manager_based.trackstand.mdp.stationary.velocity_pi import (
        IntegralJointVelocityAction,
    )

    def tensor(value):
        return value if isinstance(value, torch.Tensor) else value.torch if hasattr(value, 'torch') else wp.to_torch(value)

    from source.trackstand_rl.trackstand_rl.tasks.manager_based.trackstand.mdp.stationary.wheel_net import WheelNetAngleTracker

    cfg = TrackstandRLEnvCfgV2(domain_randomization=False)
    cfg.sim.device = args.device
    cfg.sim.use_fabric = True
    sim = SimulationContext(cfg.sim)
    bike_cfg = cfg.scene.robot.copy()
    bike_cfg.prim_path = '/World/Bike'
    # fix_root_link moves the articulation API from base_link to its Geometry parent.
    bike_cfg.articulation_root_prim_path = '/Geometry'
    bike_cfg.init_state.pos = (0., 0., 1.)
    bike_cfg.spawn.articulation_props.fix_root_link = True
    robot = Articulation(bike_cfg)
    sim.reset()
    robot.reset()
    robot.update(cfg.sim.dt)
    if not robot.is_fixed_base:
        raise RuntimeError('fixture failed: articulation base is not fixed')
    joint = robot.find_joints('rear_wheel_joint')[0][0]
    drive = robot.actuators['drive']
    # Keep front joints passive; this experiment actuates the rear only.
    robot.actuators['steering'].stiffness.zero_()
    robot.actuators['steering'].damping.zero_()
    env = SimpleNamespace(scene={'robot': robot}, num_envs=1, device=sim.device, physics_dt=cfg.sim.dt, sim=sim)
    action = IntegralJointVelocityAction(cfg.actions.drive, env)
    saved_kd = drive.damping.clone()
    dt = cfg.sim.dt
    physics_hz = round(1/dt)
    if physics_hz != 1200 or action._integral_decimation != 6:
        raise RuntimeError('current v2 clocks changed; expected physics1200/integral200')
    target_decimation = physics_hz//200
    log_decimation = physics_hz//args.log_hz
    initial_position = float(tensor(robot.data.joint_pos)[0, joint])
    initial_root = tensor(robot.data.root_pos_w).clone()
    wheel_angle = WheelNetAngleTracker(tensor(robot.data.joint_pos)[:,joint])
    plan_rows = [asdict(t) for t in plan]
    with (args.output/'plan.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=plan_rows[0])
        writer.writeheader(); writer.writerows(plan_rows)
    report = dict(
        simulator='IsaacLab', task='Trackstand-Balance-v2', completed=False,
        fixed_base=bool(robot.is_fixed_base), airborne=True, ground_plane_present=False,
        domain_randomization=False, policy=False, automatic_resets=False,
        physics_hz=physics_hz, controller_p_hz=physics_hz, integral_hz=200, target_hz=200, log_hz=args.log_hz,
        native_controller=True, can_quantization=False, current_measurement=False,
        validation_timing='Device traces/checks at every physics step; host verdict and CSV flush at phase end (up to phase duration delay)',
        model=bike_cfg.spawn.usd_path, initial_position_rad=initial_position,
        drive_config={name:getattr(bike_cfg.actuators['drive'],name) for name in (
            'stiffness','damping','effort_limit','effort_limit_sim','velocity_limit','velocity_limit_sim',
            'friction','dynamic_friction','viscous_friction')},
        plan=plan_rows, phases=[], rows=0,
        data_alignment='time_s/state/solver effort at physics-step end; target/P/I/applied effort held over preceding dt',
        passive_torque='Not directly available as separate measured channel; blank, not inferred from command minus solver effort',
        solver_effort='PhysX projected joint-axis force, not motor torque; includes solver effects',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__).with_name('drive_characterization_common.py'),
            Path(__file__).with_name('drive_characterization_buffer.py'),
            Path(inspect.getfile(IntegralJointVelocityAction)), Path(inspect.getfile(TrackstandRLEnvCfgV2)),
            Path(bike_cfg.spawn.usd_path))},
        position_semantics='Cumulative physics-rate 4pi-unwrapped native rear angle; startup zero; per-trial reference only',
        body_names=robot.body_names, body_masses_kg=tensor(robot.root_view.get_masses()).cpu().tolist(),
        body_inertias_kg_m2=tensor(robot.root_view.get_inertias()).cpu().tolist(),
    )
    output_meta = args.output/'metadata.json'
    def persist():
        output_meta.write_text(json.dumps(report, indent=2)+'\n')
    persist()
    action_input = torch.zeros((1,1), device=sim.device)
    zero = torch.zeros((), device=sim.device)
    step = 0
    core_started = time.perf_counter()
    max_disabled_effort = max_root_displacement = max_active_effort = max_control_error = 0.
    try:
        with (args.output/'samples.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for trial in plan:
                origin = float(wheel_angle.angle_rad[0])
                action.reset()
                action._physics_steps = 0  # First I sample primes, as after hardware disable.
                drive.damping.copy_(saved_kd)
                for phase, duration, enabled in ((trial.kind, trial.duration_s, True), ('disabled_rest', trial.rest_s, False)):
                    if not enabled:
                        action.reset()
                        drive.damping.zero_()  # Zero target alone would brake: disable active P as well as I.
                        robot.set_joint_velocity_target_index(target=action_input.zero_(), joint_ids=[joint])
                        robot.set_joint_effort_target_index(target=action_input.zero_(), joint_ids=[joint])
                    steps = round(duration/dt)
                    if abs(steps*dt-duration)>1e-9:
                        raise ValueError('phase duration must be an integer number of physics steps')
                    start_step = step
                    # Bounded by one phase (normally <=10 s); no per-sample CPU readbacks or file writes.
                    trace = torch.zeros((steps,11), device=sim.device)
                    states = torch.empty((steps,2*robot.num_joints), device=sim.device)
                    captured = 0
                    try:
                        for k in range(steps):
                            if not app.is_running():
                                raise KeyboardInterrupt('simulation closed')
                            input_speed = tensor(robot.data.joint_vel)[0,joint]
                            if enabled:
                                if k % target_decimation == 0:
                                    target = trial.target(k*dt)
                                    action_input.fill_(target/61.6)
                                    action.process_actions(action_input)
                                action.apply_actions()
                            robot.write_data_to_sim()
                            torch.stack((input_speed, drive.computed_effort[0,0], drive.applied_effort[0,0],
                                action.integral.torque_nm[0,0], action.integral.error_rad[0,0],
                                action.integral.limited_updates[0], action.processed_actions[0,0] if enabled else zero),
                                out=trace[k,:7])
                            sim.step(render=False)
                            robot.update(dt)
                            step += 1
                            position = tensor(robot.data.joint_pos)
                            velocity = tensor(robot.data.joint_vel)
                            wheel_angle.update(position[:,joint])
                            solver = (tensor(robot.root_view.get_dof_projected_joint_forces())[0,joint]
                                      if (k+1) % log_decimation == 0 or k == steps-1 else zero)
                            torch.stack((velocity[0,joint], wheel_angle.angle_rad[0], position[0,joint], solver),
                                        out=trace[k,7:])
                            torch.cat((position.flatten(),velocity.flatten()),
                                      out=states[k])
                            captured = k+1
                    finally:
                        if captured:
                            # Inspect all physics samples, even at reduced log rates. NaNs cannot silently pass max checks.
                            stats = phase_statistics(trace[:captured], states[:captured], tensor(robot.data.root_state_w), initial_root, enabled).cpu().tolist()
                            error = validation_error(stats)
                            max_control_error = max(max_control_error,stats[1])
                            max_active_effort = max(max_active_effort,stats[3])
                            max_disabled_effort = max(max_disabled_effort,stats[4])
                            max_root_displacement = max(max_root_displacement,stats[5])
                            report['phases'].append(dict(trial=trial.trial,phase=phase,duration_s=captured*dt,
                                steps=captured,planned_steps=steps,validation_error=error,
                                validation_statistics=[v if math.isfinite(v) else None for v in stats]))
                            # Flush completed data also when interrupted; never label an unfinished phase complete.
                            write_phase_rows(writer, trace[:captured].cpu().numpy(), trial=trial,
                                phase=phase,start_step=start_step,dt=dt,stride=log_decimation,enabled=enabled,origin=origin,report=report,complete_phase=captured==steps)
                            stream.flush()
                            persist()
                            if error:
                                raise RuntimeError(error)
                print(f'Trial {trial.trial}: {trial.kind} {trial.target_rad_s:g} rad/s complete', flush=True)
                persist()
        report['core_loop_wall_seconds'] = time.perf_counter()-core_started
        report['completed'] = True
    except BaseException as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        action.reset()
        drive.damping.zero_()
        report.update(simulated_seconds=step*dt, max_disabled_active_torque_nm=max_disabled_effort,
                      max_root_translation_m=max_root_displacement, max_applied_actuator_torque_nm=max_active_effort,
                      max_p_plus_i_contract_error_nm=max_control_error)
        persist()
        sim.stop()
    print(json.dumps({k:report[k] for k in ('completed','rows','simulated_seconds','max_disabled_active_torque_nm','max_root_translation_m')}))


if __name__ == '__main__':
    main()
