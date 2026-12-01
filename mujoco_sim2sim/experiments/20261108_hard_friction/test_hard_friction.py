"""Rear native-constraint ablation checks on the real fixed-airborne bike fixture."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT/'mujoco_sim2sim/experiments'))
sys.path.insert(0,str(ROOT/'mujoco_sim2sim/src'))
from drive_v2_characterization import Fixture
from newbike_mujoco_v2 import contract as c
from hard_friction import apply_rear_friction, apply_friction_mode, patched_v2_environment, rear_friction_telemetry


class FrictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Fixture(c.DEFAULT_MJCF, 1200)
        cls.original = copy.copy(cls.fixture.model)
        cls.model = copy.copy(cls.original)
        cls.patch = apply_rear_friction(cls.model)
        cls.noslip_model = copy.copy(cls.original)
        apply_friction_mode(cls.noslip_model, 'noslip_all')
        cls.dof,cls.qadr,cls.act = cls.fixture.rear_dof,cls.fixture.rear_qpos,cls.fixture._acts[1]
        cls.results = []

    def probe(self, torque, external=0., speed=0., duration=5., patched=True, noslip=False):
        model=self.noslip_model if noslip else self.model if patched else self.original
        data=mujoco.MjData(model)
        data.qvel[self.dof]=speed
        data.ctrl[self.act]=torque
        data.qfrc_applied[self.dof]=external
        power=[];force=[];speeds=[]
        for _ in range(round(duration/model.opt.timestep)):
            mujoco.mj_forward(model,data)
            loss=rear_friction_telemetry(model,data)
            self.assertEqual(loss['constraint_count'],1)
            power.append(loss['friction_torque_nm']*data.qvel[self.dof])
            force.append(loss['friction_torque_nm'])
            mujoco.mj_step(model,data)
            speeds.append(data.qvel[self.dof])
        result=dict(torque_nm=torque,external_nm=external,initial_speed_rad_s=speed,
                    duration_s=duration,mode='noslip_all' if noslip else 'rear_near_hard' if patched else 'baseline',final_speed_rad_s=float(speeds[-1]),
                    displacement_rad=float(data.qpos[self.qadr]),max_abs_friction_nm=float(np.max(np.abs(force))),
                    max_friction_power_w=float(np.max(power)),friction_work_j=float(np.sum(power)*model.opt.timestep))
        self.results.append(result)
        self.assertLessEqual(result['max_abs_friction_nm'],.106+1e-9)
        self.assertTrue(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        return result

    def test_only_one_parameter_changes(self):
        for name in dir(self.original):
            original=getattr(self.original,name)
            if isinstance(original,np.ndarray):
                expected=original.copy()
                if name=='dof_solimp':expected[self.dof,0]=.9999
                np.testing.assert_array_equal(getattr(self.model,name),expected,err_msg=name)
        self.assertEqual(self.patch['solref'],[.02,1.])
        self.assertEqual(self.model.opt.noslip_iterations,self.original.opt.noslip_iterations)

    def test_subthreshold_and_breakaway_both_signs(self):
        for sign in (-1,1):
            for magnitude in (0.,.05,.105):
                result=self.probe(sign*magnitude)
                # Declared near-hard tolerance, NOT an exact zero-speed requirement.
                self.assertLess(abs(result['final_speed_rad_s']),.0004)
                self.assertLess(abs(result['displacement_rad']),.002)
            result=self.probe(sign*.107)
            self.assertGreater(sign*result['final_speed_rad_s'],1.)

    def test_coasting_dissipates_and_external_load_counts(self):
        for sign in (-1,1):
            coast=self.probe(0.,speed=sign*3.,duration=.5)
            self.assertLess(abs(coast['final_speed_rad_s']),.0004)
            self.assertLess(coast['friction_work_j'],0.)
            self.assertLessEqual(coast['max_friction_power_w'],1e-10)
            # Large actuator command can remain below breakaway after an opposing load.
            restrained=self.probe(sign*.12,external=-sign*.07)
            self.assertLess(abs(restrained['final_speed_rad_s']),.0004)
            # Subthreshold motor alone must move if an assisting external torque lifts net load above threshold.
            assisted=self.probe(sign*.05,external=sign*.06)
            self.assertGreater(sign*assisted['final_speed_rad_s'],1.)

    def test_baseline_and_noslip_scope(self):
        unchanged=copy.copy(self.original)
        apply_friction_mode(unchanged,'baseline')
        for name in dir(self.original):
            value=getattr(self.original,name)
            if isinstance(value,np.ndarray):
                np.testing.assert_array_equal(getattr(unchanged,name),value,err_msg=name)
                np.testing.assert_array_equal(getattr(self.noslip_model,name),value,err_msg=name)
        for name in dir(self.original.opt):
            if name.startswith('_'):continue
            value=getattr(self.original.opt,name)
            other=getattr(self.noslip_model.opt,name)
            if name=='noslip_iterations':self.assertEqual(other,10)
            elif name=='noslip_tolerance':self.assertEqual(other,1e-10)
            elif isinstance(value,np.ndarray):np.testing.assert_array_equal(other,value,err_msg=name)
            elif isinstance(value,(int,float)):self.assertEqual(other,value,name)
        for sign in (-1,1):
            for torque in (0.,.05,.105):
                result=self.probe(sign*torque,noslip=True)
                self.assertLess(abs(result['final_speed_rad_s']),1e-8)
                self.assertLess(abs(result['displacement_rad']),1e-8)
            coast=self.probe(0.,speed=sign*3.,duration=.5,noslip=True)
            self.assertLess(coast['friction_work_j'],0.)
            self.assertLessEqual(coast['max_friction_power_w'],1e-10)

    def test_constructor_patch_and_restoration(self):
        from newbike_mujoco_v2.env import BikeBalanceEnv
        from newbike_mujoco_v2.model import load_trackstand_model
        original=BikeBalanceEnv.__init__
        free_model=load_trackstand_model(c.DEFAULT_MJCF,physics_hz=1200)
        with patched_v2_environment('rear_near_hard') as configurations:
            env=BikeBalanceEnv(model=free_model,seed=42,enable_dr=True,physics_hz=1200)
            self.assertEqual(len(configurations),1)
            env.reset()
            self.assertEqual(env.model.dof_solimp[env._rear_dof,0],.9999)
            self.assertEqual(env.decimation,24)
            self.assertEqual(env.integral_decimation,6)
        self.assertIs(BikeBalanceEnv.__init__,original)
        # The caller's source model was copied and remains unchanged.
        self.assertEqual(free_model.dof_solimp[env._rear_dof,0],.9)

    def test_native_baseline_reference(self):
        for sign in (-1,1):
            result=self.probe(sign*.105,patched=False)
            self.assertGreater(abs(result['final_speed_rad_s']),.1)

    def test_protected_files_unchanged(self):
        manifest=json.loads((HERE/'protected_manifest.json').read_text())
        for path,digest in manifest.items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest,path)

    @classmethod
    def tearDownClass(cls):
        (HERE/'fixture_results.json').write_text(json.dumps(dict(patch=cls.patch,probes=cls.results),indent=2)+'\n')

if __name__=='__main__':unittest.main()
