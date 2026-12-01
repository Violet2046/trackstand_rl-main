"""CPU Torch equivalence and native-state isolation for controller_float32."""

import ast
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
from collections.abc import Sequence
import sys
import textwrap
import unittest

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "mujoco_sim2sim/src"))
from newbike_mujoco_v2 import contract as c
from newbike_mujoco_v2.env import BikeBalanceEnv
from newbike_mujoco_v2.model import build_env_from_mjcf
from newbike_mujoco_v2.viewer_envs import ViewerEnvGroup
from precision_profiles import (
    PROFILES, SOURCE_SHA256, Float32VelocityIntegral, controller_torques,
    float32_step, patched_v2_environment, target_update,
)

torch.set_num_threads(1)
RESULTS = {"profiles": {}, "completed": False}
SEEDS = (42, 142, 242, 342)
NATIVE_STEP = BikeBalanceEnv.step


def group(seed):
    first, _ = build_env_from_mjcf(c.DEFAULT_MJCF, seed, True, physics_hz=1200)
    return ViewerEnvGroup(first, 2, seed)


def source_class(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def dump(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


class PrecisionTests(unittest.TestCase):
    def test_float32_matches_cpu_torch_source_equations(self):
        integral_path = ROOT / "isaaclab_train/source/trackstand_rl/trackstand_rl/tasks/manager_based/trackstand/mdp/stationary/velocity_pi.py"
        reference_type = source_class(integral_path, "VelocityIntegral", {"torch": torch, "math": math, "Sequence": Sequence})
        rng = np.random.default_rng(20261108)  # Test fixture RNG, never an environment RNG.
        errors = np.concatenate(([0., 20., -20., 100., -100.], np.full(1000, 2.), np.full(1000, -2.),
                                 rng.normal(0, 25, 2048))).astype(np.float32)
        for gain in (0., 3.3):
            reference = reference_type(torch.zeros((1, 1), dtype=torch.float32), gain)
            actual = Float32VelocityIntegral(gain)
            for index, error in enumerate(errors):
                if index in (1, 128, 2020):
                    reference.reset()
                    actual.reset()
                reference.update(torch.tensor([[error]], dtype=torch.float32), .005,
                                 torch.tensor([[.3]], dtype=torch.float32), torch.tensor([[6.28]], dtype=torch.float32))
                actual.update(error, .005, .3, 6.28)
                for field in ("error_rad", "torque_nm", "previous_error"):
                    expected = np.float32(getattr(reference, field).item())
                    value = getattr(actual, field)
                    self.assertIsInstance(value, np.float32)
                    self.assertEqual(value.view(np.uint32), expected.view(np.uint32), f"{gain}:{index}:{field}")
                self.assertEqual(actual.initialized, bool(reference.initialized.item()))
                self.assertEqual(actual.limited_updates, int(reference.limited_updates.item()))

        class StockPositionAction:
            def process_actions(self, actions):
                self._processed_actions = (actions * c.STEER_SCALE).clamp(-c.STEER_POSITION_LIMIT, c.STEER_POSITION_LIMIT)

        path = ROOT / "isaaclab_train/source/trackstand_rl/trackstand_rl/tasks/manager_based/trackstand/mdp/stationary/actions.py"
        reference_target_type = source_class(path, "SlewLimitedJointPositionAction", {
            "JointPositionAction": StockPositionAction, "torch": torch, "Sequence": Sequence, "math": math,
        })
        reference_target = reference_target_type.__new__(reference_target_type)
        reference_target._last_target = torch.zeros((1, 1), dtype=torch.float32)
        reference_target._max_target_step_rad = c.STEER_SLEW_RATE * c.CONTROL_DT
        held = np.float32(0.)
        actions = np.concatenate((np.array([[0., 0.], [10., 10.], [-10., -10.], [1., 1.], [-1., -1.]]),
                                  rng.uniform(-2, 2, size=(512, 2)))).astype(np.float32)
        for action in actions:
            reference_target.process_actions(torch.tensor([[action[0]]], dtype=torch.float32))
            expected_steer = np.float32(reference_target._processed_actions.item())
            expected_drive = np.float32((torch.tensor(action[1], dtype=torch.float32) * c.DRIVE_SCALE).clamp(
                -c.DRIVE_SPEED_LIMIT, c.DRIVE_SPEED_LIMIT).item())
            held, drive = target_update(action, held)
            self.assertEqual(held.view(np.uint32), expected_steer.view(np.uint32))
            self.assertEqual(drive.view(np.uint32), expected_drive.view(np.uint32))
        # Direct Torch IdealPD grouping, with zero rear stiffness and steering I.
        for values in rng.normal(size=(1024, 5)):
            target, position, velocity, drive_error, integral = values
            computed, applied = controller_torques(target, position, velocity, drive_error, integral,
                                                   [10., 0.], [.2, .3], [5.6, 6.28])
            t, p, v, e, i = [torch.tensor(value, dtype=torch.float32) for value in values]
            expected = torch.stack((10. * (t - p) + .2 * (0. - v) + 0., 0. + .3 * e + i))
            bounds = torch.tensor([5.6, 6.28], dtype=torch.float32)
            np.testing.assert_array_equal(computed.view(np.uint32), expected.numpy().view(np.uint32))
            np.testing.assert_array_equal(applied.view(np.uint32), expected.clamp(-bounds, bounds).numpy().view(np.uint32))
        RESULTS["torch_equivalence"] = dict(
            integral_updates=2 * len(errors), gain_cases=[0., 3.3], resets_per_gain=3,
            source_steering_target_updates=len(actions), pd_pi_torque_cases=1024,
            equality="bitwise float32; integral extracted from active Torch source class",
            torch=torch.__version__, device="cpu", threads=1,
        )

    def test_non_controller_step_ast_is_identical(self):
        def nodes(function):
            body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
            return body[1:] if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else body
        native, treatment = nodes(NATIVE_STEP), nodes(float32_step)
        self.assertEqual(dump(native[:3]), dump(treatment[:3]))
        native_for = next(node for node in native if isinstance(node, ast.For))
        treatment_for = next(node for node in treatment if isinstance(node, ast.For))
        # Rear integral scheduling and integer physics counter are unchanged.
        self.assertEqual(dump(native_for.body[1:3]), dump(treatment_for.body[1:3]))
        def motor_tail(body):
            index = next(index for index, node in enumerate(body) if isinstance(node, ast.If)
                         and isinstance(node.test, ast.UnaryOp))
            return body[index:]
        self.assertEqual(dump(motor_tail(native_for.body)), dump(motor_tail(treatment_for.body)))
        # Entire post-physics forward/termination/reward/observation/return tail.
        self.assertEqual(dump(native[native.index(native_for) + 1:]), dump(treatment[treatment.index(treatment_for) + 1:]))
        RESULTS["non_controller_step_ast"] = "input checks, integral schedule, motor/physics/counter/projection tail and postphysics tail identical"

    def assert_models_equal(self, env, native):
        for name in dir(native.model):
            value = getattr(native.model, name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(getattr(env.model, name), value, err_msg=name)
        for name in dir(native.model.opt):
            if name.startswith("_"):
                continue
            value, actual = getattr(native.model.opt, name), getattr(env.model.opt, name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(actual, value)
            elif isinstance(value, (int, float)):
                self.assertEqual(actual, value)
        for name in ("kp", "kd", "_limits", "_dr_mass0", "_dr_ipos0", "_dr_inertia0", "_dr_friction0",
                     "_dr_friction_buckets", "_com_isaac_to_mj", "_dr_body_ids", "_dr_geom_ids"):
            np.testing.assert_array_equal(getattr(env, name), getattr(native, name), err_msg=name)
        for name in ("physics_dt", "CTRL_DT", "integral_dt", "decimation", "integral_decimation",
                     "velocity_limit_mode", "reset_ranges", "STEER_SCALE", "DRIVE_SCALE", "MAX_STEPS"):
            self.assertEqual(getattr(env, name), getattr(native, name))
        self.assertEqual(env.enabled_terms, native.enabled_terms)
        self.assertEqual(env.data.qpos.dtype, np.float64)
        self.assertEqual(env.data.qvel.dtype, np.float64)

    def test_profiles_seeds_resets_finite_and_observer_nesting(self):
        self.assertEqual(set(PROFILES), {"baseline", "controller_float32"})
        for profile in PROFILES:
            RESULTS["profiles"][profile] = {}
            for seed in SEEDS:
                with self.subTest(profile=profile, seed=seed):
                    native = group(seed)
                    with patched_v2_environment(profile) as configurations:
                        # Analyst hooks must wrap the selected treatment method.
                        selected = BikeBalanceEnv.step
                        observed_calls = []
                        def observed(env, *args, **kwargs):
                            result = selected(env, *args, **kwargs)
                            observed_calls.append(env)
                            return result
                        BikeBalanceEnv.step = observed
                        candidate = group(seed)
                        for _ in range(3):
                            np.testing.assert_array_equal(candidate.reset(), native.reset())
                            for env, reference in zip(candidate.envs, native.envs):
                                self.assert_models_equal(env, reference)
                                np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                                np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                                self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
                                for name in reference.dr:
                                    np.testing.assert_array_equal(env.dr[name], reference.dr[name])
                                if profile != "baseline":
                                    for field in ("error_rad", "torque_nm", "previous_error"):
                                        self.assertIsInstance(getattr(env.integral, field), np.float32)
                                        self.assertEqual(getattr(env.integral, field), 0.)
                                    self.assertFalse(env.integral.initialized)
                                    self.assertIsInstance(env._steer_cmd, np.float32)
                        for action in ([.2, .15], [-.15, -.1], [.05, 0.], [-.05, .1]) * 2:
                            for env in candidate.envs:
                                obs, _ = env.step(action)
                                for value in (obs, env.data.qpos, env.data.qvel, env.physics_computed_torques,
                                              env.physics_torques, env.physics_drive_integral_nm):
                                    self.assertTrue(np.isfinite(value).all())
                                self.assertTrue((np.abs(env.physics_torques) <= env._limits + 1e-9).all())
                                if profile != "baseline":
                                    np.testing.assert_array_equal(env.physics_computed_torques,
                                        env.physics_computed_torques.astype(np.float32).astype(np.float64))
                                    self.assertIsInstance(env.integral.torque_nm, np.float32)
                                    self.assertIsInstance(env._drive_cmd, np.float32)
                        self.assertEqual(len(observed_calls), 16)
                        warnings = [np.asarray(env.data.warning.number).tolist() for env in candidate.envs]
                        self.assertTrue(np.all(np.asarray(warnings) == 0))
                        for env in candidate.envs:
                            self.assertEqual(env._physics_steps, 192)
                            self.assertAlmostEqual(env.data.time, .16, places=14)
                        json.dumps(configurations, allow_nan=False)
                        RESULTS["profiles"][profile][str(seed)] = dict(
                            status="pass", paired_reset_rounds=3, environments=2,
                            smoke_policy_intervals_per_env=8, warning_counts_per_env=warnings,
                            analyst_observer_calls=len(observed_calls), configurations=configurations,
                        )
                    del native, candidate
                    gc.collect()

    def test_baseline_identity_restoration_and_protected_inputs(self):
        originals = BikeBalanceEnv.__init__, BikeBalanceEnv.reset, BikeBalanceEnv.step
        native = group(42)
        with patched_v2_environment("baseline"):
            self.assertIs(BikeBalanceEnv.step, NATIVE_STEP)
            candidate = group(42)
            np.testing.assert_array_equal(candidate.reset(), native.reset())
            for action in ([.2, -.1], [-.1, .2], [0., 0.], [.1, .1]):
                for env, reference in zip(candidate.envs, native.envs):
                    # Baseline context leaves both methods native.
                    actual, done = env.step(action)
                    expected, expected_done = reference.step(action)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(done, expected_done)
                    np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                    np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                    np.testing.assert_array_equal(env.physics_torques, reference.physics_torques)
                    self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
        for profile in PROFILES:
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with patched_v2_environment(profile):
                    group(42)
                    raise RuntimeError("intentional")
            self.assertEqual((BikeBalanceEnv.__init__, BikeBalanceEnv.reset, BikeBalanceEnv.step), originals)
        with self.assertRaises(ValueError):
            with patched_v2_environment("unregistered"):
                pass
        protected = json.loads((HERE / "precision_protected_manifest.json").read_text())
        for relative, expected in protected.items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected, relative)
        RESULTS["protected_files_checked"] = len(protected)
        RESULTS["baseline_identity"] = "2env x4policy steps bit-identical; baseline class step unwrapped"


if __name__ == "__main__":
    result = unittest.main(exit=False)
    RESULTS.update(completed=result.result.wasSuccessful(), tests_run=result.result.testsRun,
                   failures=len(result.result.failures), errors=len(result.result.errors), seeds=list(SEEDS),
                   helper_sha256=hashlib.sha256((HERE / "precision_profiles.py").read_bytes()).hexdigest(),
                   test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_sha256=SOURCE_SHA256,
                   python=sys.version, mujoco=mujoco.__version__, numpy=np.__version__, torch=torch.__version__)
    (HERE / "precision_validation.json").write_text(json.dumps(RESULTS, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
