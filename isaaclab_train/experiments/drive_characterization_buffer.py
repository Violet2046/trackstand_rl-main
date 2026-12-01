"""Phase-batched tensor checks and CSV serialization; no simulator or CAN imports."""

# Each trace row spans one integration interval: seven input values, four responses.
TRACE_FIELDS = ('input_velocity', 'computed', 'applied', 'integral', 'integral_error',
                'limited_updates', 'target', 'velocity', 'position', 'raw_position', 'solver_effort')


def log_indices(steps, stride, include_final=True):
    """End-of-interval samples, including the last interval even off the grid."""
    return [i for i in range(steps) if (i+1) % stride == 0 or (include_final and i == steps-1)]


def phase_statistics(trace, state, root_state, initial_root, enabled):
    """Return device scalars; inspect on host once after the whole phase.

    state holds every physics-step joint position/velocity; root_state is checked at phase end.
    Unlogged solver-effort cells in trace are initialized to zero.
    """
    import torch
    expected = .3*(trace[:,6]-trace[:,0])+trace[:,3] if enabled else torch.zeros_like(trace[:,1])
    return torch.stack((
        (~torch.isfinite(trace).all() | ~torch.isfinite(state).all() | ~torch.isfinite(root_state).all()).to(trace.dtype),
        (trace[:,1]-expected).abs().max(),
        (trace[:,2]-trace[:,1].clamp(-6.28,6.28)).abs().max(),
        trace[:,2].abs().max(),
        trace[:,2].abs().max() if not enabled else trace.new_zeros(()),
        (root_state[:,:3]-initial_root).abs().max(),
    ))


def validation_error(stats):
    finite_error, control_error, clip_error, _, disabled_effort, _ = stats
    if finite_error:
        return 'non-finite simulated/controller state during phase'
    if control_error > 2e-5 or clip_error > 2e-5:
        return 'native rear P+I/clip contract mismatch during phase'
    if disabled_effort > 1e-8:
        return 'disabled active actuator torque is not zero during phase'
    return None


def write_phase_rows(writer, trace, *, trial, phase, start_step, dt, stride, enabled, origin, report=None, complete_phase=True):
    """trace is already on CPU; write the unchanged public CSV field semantics."""
    indices = log_indices(len(trace), stride, include_final=complete_phase)
    written = 0
    try:
        for k in indices:
            v, computed, applied, integral, error, limited, target, speed, pos, raw, solver = map(float,trace[k])
            # Reconstruct the requested target in Python precision, just like the original loop.
            requested = trial.target((k//6)*6*dt) if enabled else None
            writer.writerow(dict(simulator='IsaacLab',time_s=(start_step+k+1)*dt,trial=trial.trial,phase=phase,
                phase_elapsed_s=(k+1)*dt,target_velocity_rad_s=requested,velocity_rad_s=speed,
                position_rad=pos,trial_position_rad=pos-origin,actuator_torque_nm=applied,
                computed_torque_nm=computed,integral_torque_nm=integral,integral_error_rad=error,
                integral_limited_updates=int(limited),passive_torque_nm=None,solver_joint_effort_nm=solver,
                input_velocity_rad_s=v,raw_position_rad=raw))
            written += 1
    finally:
        if report is not None:
            report['rows'] += written
    return len(indices)
