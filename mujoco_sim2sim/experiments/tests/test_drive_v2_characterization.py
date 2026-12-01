import importlib.util
from pathlib import Path
import sys

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'drive_v2_characterization.py'
spec = importlib.util.spec_from_file_location('mujoco_drive_characterization', SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_fixture_and_native_properties():
    fixture = module.Fixture(module.c.DEFAULT_MJCF)
    native = module.BikeBalanceEnv(scene_path=module.c.DEFAULT_MJCF, enable_dr=False)
    assert fixture.model.nv == 3
    assert fixture.data.ncon == 0
    np.testing.assert_array_equal(fixture.model.body_mass, native.model.body_mass)
    np.testing.assert_array_equal(fixture.model.body_inertia, native.model.body_inertia)
    assert fixture.model.dof_frictionloss[fixture.rear_dof] == .106
    assert fixture.model.dof_damping[fixture.rear_dof] == 0.
    np.testing.assert_array_equal(fixture.model.actuator_forcerange, native.model.actuator_forcerange)


def test_pi_and_disabled_coasting():
    fixture = module.Fixture(module.c.DEFAULT_MJCF)
    trial = module.make_plan()[0]
    native = module.VelocityIntegral(module.c.DRIVE_INTEGRAL_GAIN)
    for step in range(1200):
        error = trial.target(0.) - fixture.data.qvel[fixture.rear_dof]
        if step % 6 == 0:
            native.update(error, .005, .3, 6.28)
        fixture.control(trial, step, True)
        assert fixture.integral.torque_nm == native.torque_nm
        assert np.isclose(fixture.data.qfrc_actuator[fixture.rear_dof], np.clip(.3*error+native.torque_nm, -6.28, 6.28))
        fixture.advance()
    assert fixture.data.qpos[fixture.rear_qpos] != 0.
    initial_speed = abs(fixture.data.qvel[fixture.rear_dof])
    fixture.integral.reset()
    for step in range(2400):
        fixture.control(trial, step, False)
        assert fixture.data.qfrc_actuator[fixture.rear_dof] == 0.
        assert fixture.integral.torque_nm == 0.
        fixture.advance()
    assert abs(fixture.data.qvel[fixture.rear_dof]) < initial_speed
    np.testing.assert_array_equal(fixture.data.body('base_link').xpos, fixture.base_position)
    np.testing.assert_array_equal(fixture.data.body('base_link').xmat, fixture.base_rotation)
    assert fixture.data.ncon == 0


def test_native_effort_clip_and_target_hold():
    fixture = module.Fixture(module.c.DEFAULT_MJCF)
    trial = module.make_plan()[598]  # +30 rad/s
    fixture.control(trial, 0, True)
    assert fixture.computed == 9.
    assert fixture.data.qfrc_actuator[fixture.rear_dof] == 6.28
    assert fixture.integral.torque_nm == 0.
    sine = module.make_plan()[-1]
    fixture.control(sine, 0, True)
    assert fixture.target == 0.
    fixture.control(sine, 5, True)
    assert fixture.target == 0.
    fixture.control(sine, 6, True)
    assert np.isclose(fixture.target, 4*np.sin(2*np.pi*10*.005))


def test_plan_signs_and_duration():
    plan = module.make_plan()
    assert len(plan) == 605
    assert [t.target_rad_s for t in plan[:600]] == [sign*i/10 for i in range(1,301) for sign in (1,-1)]
    assert sum(t.duration_s+t.rest_s for t in plan) == 4260
