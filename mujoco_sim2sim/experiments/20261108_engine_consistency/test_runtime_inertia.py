"""CPU verification for the separately registered nominal/runtime inertia cases.

Run from mujoco_sim2sim:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 \
      experiments/20261108_engine_consistency/test_runtime_inertia.py -v
Only new runtime_inertia_validation.json is written; no checkpoint inference.
"""

import copy
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import unittest

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "mujoco_sim2sim/src"))
from newbike_mujoco_v2 import contract as c
from newbike_mujoco_v2.env import BikeBalanceEnv
from newbike_mujoco_v2 import model as model_module
from newbike_mujoco_v2.viewer_envs import ViewerEnvGroup
from runtime_inertia import (
    INPUT_SHA256, PROFILES, body_tensor_cad, load_inputs, patched_v2_environment, principal_axes,
    rotation_from_wxyz,
)


SEEDS = (42, 142, 242, 342)
DERIVED_ARRAYS = {"actuator_acc0", "body_invweight0", "dof_M0", "dof_invweight0"}
INTENDED_ARRAYS = {"body_inertia", "body_iquat"}
RESULTS = {"profiles": {}, "completed": False}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_group(seed):
    first, _ = model_module.build_env_from_mjcf(c.DEFAULT_MJCF, seed, True, physics_hz=1200)
    return ViewerEnvGroup(first, 2, seed)


def precision_tolerance(tensor):
    return 128 * np.finfo(float).eps * np.linalg.norm(tensor, ord=2)


class RuntimeInertiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = load_inputs()
        cls.originals = (BikeBalanceEnv.__init__, BikeBalanceEnv._apply_dr_episode)
        cls.protected = json.loads((HERE / "runtime_inertia_protected_manifest.json").read_text())
        RESULTS.update(
            seeds=list(SEEDS), environments_per_seed=2, reset_rounds_per_profile_seed=3,
            smoke_policy_steps_per_env=8, input_sha256=INPUT_SHA256,
            helper_sha256=digest(HERE / "runtime_inertia.py"),
            python=sys.version, executable=sys.executable, platform=platform.platform(),
            mujoco=mujoco.__version__, numpy=np.__version__,
        )

    def assert_model_isolation(self, actual, native, profile):
        differences = {}
        allowed = INTENDED_ARRAYS | DERIVED_ARRAYS if profile != "baseline" else set()
        for name in dir(native.model):
            before = getattr(native.model, name)
            after = getattr(actual.model, name)
            if isinstance(before, np.ndarray):
                if not np.array_equal(before, after):
                    differences[name] = dict(
                        changed_entries=int(np.count_nonzero(before != after)),
                        max_abs=float(np.abs(before - after).max()),
                        before_sha256=hashlib.sha256(before.tobytes()).hexdigest(),
                        after_sha256=hashlib.sha256(after.tobytes()).hexdigest(),
                    )
                if name not in allowed:
                    np.testing.assert_array_equal(after, before, err_msg=f"{profile}:{name}")
            elif not name.startswith("_") and isinstance(before, (int, float, str, bytes)):
                self.assertEqual(after, before, f"{profile}:{name}")
        for name in dir(native.model.opt):
            if name.startswith("_"):
                continue
            before, after = getattr(native.model.opt, name), getattr(actual.model.opt, name)
            if isinstance(before, np.ndarray):
                np.testing.assert_array_equal(after, before, err_msg=f"opt.{name}")
            elif isinstance(before, (int, float)):
                self.assertEqual(after, before, f"opt.{name}")
        return differences

    def assert_contract(self, env, native, profile):
        for name in ("kp", "kd", "_limits", "_dr_body_ids", "_dr_geom_ids", "_dr_friction_buckets",
                     "_dr_mass0", "_dr_ipos0", "_dr_friction0", "_com_isaac_to_mj"):
            np.testing.assert_array_equal(getattr(env, name), getattr(native, name), err_msg=f"{profile}:{name}")
        for name in ("physics_dt", "CTRL_DT", "integral_dt", "decimation", "integral_decimation",
                     "velocity_limit_mode", "reset_ranges", "STEER_SCALE", "DRIVE_SCALE", "MAX_STEPS"):
            self.assertEqual(getattr(env, name), getattr(native, name), f"{profile}:{name}")
        self.assertEqual(env.integral.gain_nm_per_rad, native.integral.gain_nm_per_rad)
        self.assertEqual(env.enabled_terms, native.enabled_terms)

    def assert_target_tensors(self, env, profile):
        errors = []
        for body in self.inputs["bodies"]:
            body_id = env.model.body(body["cad_body"]).id
            rotation = np.asarray(body["zero_pose_cad_to_world"])
            usd_rotation = np.asarray(body["zero_pose_usd_to_world"])
            source = "nominal_equivalent_mean_kg_m2" if profile == "isaac_runtime_inertia" else "native_nominal_body_tensor_kg_m2"
            tensor = np.asarray(body[source])
            expected = usd_rotation @ ((tensor + tensor.T) * .5) @ usd_rotation.T
            # Native DR has one multiplier per physical body; orientation and
            # the nominal cache must persist through all reset rounds.
            mass_scale = 1. if env.dr is None else env.dr["mass_scale"][np.flatnonzero(env._dr_body_ids == body_id)[0]]
            expected *= mass_scale
            actual = rotation @ body_tensor_cad(env.model, body_id) @ rotation.T
            np.testing.assert_allclose(actual, expected, rtol=0, atol=precision_tolerance(expected))
            errors.append(float(np.abs(actual - expected).max()))
            principal_rotation = rotation_from_wxyz(env.model.body_iquat[body_id])
            np.testing.assert_allclose(principal_rotation.T @ principal_rotation, np.eye(3), rtol=0, atol=2e-15)
            self.assertAlmostEqual(np.linalg.det(principal_rotation), 1., places=14)
            self.assertTrue((env.model.body_inertia[body_id] > 0).all())
            # Native cached principal moments scale with that same native draw.
            dr_index = np.flatnonzero(env._dr_body_ids == body_id)[0]
            np.testing.assert_allclose(env.model.body_inertia[body_id], env._dr_inertia0[dr_index] * mass_scale,
                                       rtol=0, atol=precision_tolerance(expected))
        return errors

    def test_measured_inputs_and_independent_mapping(self):
        self.assertEqual(set(PROFILES), {"baseline", "isaac_nominal_inertia", "isaac_runtime_inertia"})
        before = json.loads((ROOT / "isaaclab_train/reports/20261108_engine_consistency/probe_64x1/before_reset.json").read_text())
        after = json.loads((ROOT / "isaaclab_train/reports/20261108_engine_consistency/probe_64x1/after_reset.json").read_text())
        mapping = json.loads((ROOT / "mujoco_sim2sim/reports/20261108_engine_consistency/audit/inertia_frame_mapping.json").read_text())
        masses_before, masses_after = np.asarray(before["native"]["get_masses"]), np.asarray(after["native"]["get_masses"])
        tensors_after = np.asarray(after["native"]["get_inertias"]).reshape(64, 4, 3, 3).transpose(0, 1, 3, 2)
        normalized = tensors_after / (masses_after / masses_before)[:, :, None, None]
        RESULTS["measurement_reconstruction"] = []
        for body in self.inputs["bodies"]:
            index = before["body_names"].index(body["usd_body"])
            nominal = np.asarray(before["native"]["get_inertias"])[0, index].reshape(3, 3).T
            np.testing.assert_array_equal(nominal, body["native_nominal_body_tensor_kg_m2"])
            samples = normalized[:, index]
            mean = np.asarray(body["nominal_equivalent_mean_kg_m2"])
            np.testing.assert_allclose(samples.mean(0), mean, rtol=0, atol=precision_tolerance(mean))
            max_deviation = float(np.abs(samples - mean).max())
            self.assertAlmostEqual(max_deviation, body["max_abs_deviation_from_mean_kg_m2"], places=17)
            independent = next(item for item in mapping["body_mapping"] if item["native_body"] == body["usd_body"])
            np.testing.assert_array_equal(body["zero_pose_cad_to_world"], independent["mujoco_reference_rotation_world_from_cad"])
            np.testing.assert_array_equal(body["zero_pose_usd_to_world"], independent["usd_zero_pose_rotation_world"])
            RESULTS["measurement_reconstruction"].append(dict(
                body=body["usd_body"], native_samples=64, max_abs_deviation_from_runtime_mean_kg_m2=max_deviation,
                mean_symmetrization_max_abs_kg_m2=float(np.abs((mean + mean.T) / 2 - mean).max()),
            ))
        json.dumps(PROFILES, allow_nan=False)

    def test_seeds_resets_isolation_reconstruction_and_finite_coupling(self):
        actions = ([.2, .15], [-.15, -.1], [.05, 0.], [-.05, .1]) * 2
        for profile in PROFILES:
            RESULTS["profiles"][profile] = {}
            for seed in SEEDS:
                with self.subTest(profile=profile, seed=seed):
                    native = make_group(seed)
                    with patched_v2_environment(profile) as configurations:
                        candidate = make_group(seed)
                        self.assertEqual(len(configurations), 2)
                        constructor_diffs, tensor_errors = [], []
                        for env, reference in zip(candidate.envs, native.envs):
                            self.assert_contract(env, reference, profile)
                            constructor_diffs.append(self.assert_model_isolation(env, reference, profile))
                            if profile != "baseline":
                                self.assertEqual(set(constructor_diffs[-1]), INTENDED_ARRAYS | DERIVED_ARRAYS)
                                tensor_errors.extend(self.assert_target_tensors(env, profile))
                        reset_diffs = []
                        for assignment in range(3):
                            observations_reference, observations = native.reset(), candidate.reset()
                            np.testing.assert_array_equal(observations, observations_reference)
                            for index, (env, reference) in enumerate(zip(candidate.envs, native.envs)):
                                np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                                np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                                np.testing.assert_array_equal(env.data.ctrl, reference.data.ctrl)
                                self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
                                self.assertEqual(set(env.dr), set(reference.dr))
                                for name in reference.dr:
                                    np.testing.assert_array_equal(env.dr[name], reference.dr[name], err_msg=name)
                                reset_diffs.append(self.assert_model_isolation(env, reference, profile))
                                if profile != "baseline":
                                    tensor_errors.extend(self.assert_target_tensors(env, profile))
                                self.assertEqual(configurations[index]["inertia_applications"][-1]["assignment_index"], assignment)
                        for action in actions:
                            for env in candidate.envs:
                                observations, _ = env.step(action)
                                self.assertTrue(np.isfinite(observations).all())
                                for value in (env.data.qpos, env.data.qvel, env.physics_computed_torques,
                                              env.physics_drive_integral_nm, env.physics_torques):
                                    self.assertTrue(np.isfinite(value).all())
                                self.assertTrue((np.abs(env.physics_torques) <= env._limits + 1e-9).all())
                        warnings = [np.asarray(env.data.warning.number).tolist() for env in candidate.envs]
                        self.assertTrue(np.all(np.asarray(warnings) == 0), warnings)
                        for env in candidate.envs:
                            self.assertEqual(env._physics_steps, 192)
                            self.assertAlmostEqual(env.data.time, .16, places=14)
                        json.dumps(configurations, allow_nan=False)
                        RESULTS["profiles"][profile][str(seed)] = dict(
                            status="pass", constructor_diffs=constructor_diffs, reset_diffs=reset_diffs,
                            max_common_frame_tensor_error_kg_m2=None if not tensor_errors else max(tensor_errors),
                            warning_counts_per_env=warnings, configurations=copy.deepcopy(configurations),
                        )
                    del candidate, native
                    gc.collect()

    def test_baseline_rollforward_is_bit_identical(self):
        native = make_group(42)
        with patched_v2_environment("baseline"):
            candidate = make_group(42)
            np.testing.assert_array_equal(native.reset(), candidate.reset())
            for action in ([.2, -.1], [-.1, .2], [0., 0.], [.1, .1]):
                for env, reference in zip(candidate.envs, native.envs):
                    actual, actual_done = env.step(action)
                    expected, expected_done = reference.step(action)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual_done, expected_done)
                    np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                    np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                    np.testing.assert_array_equal(env.physics_torques, reference.physics_torques)
                    self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
        RESULTS["baseline_identity"] = "2env x4policy steps bit-identical to unpatched"

    def test_principal_basis_and_rejections(self):
        tensor = np.array([[3., -.5, .4], [-.5, 4., -.2], [.4, -.2, 5.]])
        moments, quaternion, basis = principal_axes(tensor)
        self.assertGreater(np.linalg.det(basis), 0.)
        np.testing.assert_allclose((basis * moments) @ basis.T, tensor, rtol=0, atol=precision_tolerance(tensor))
        rotation = rotation_from_wxyz(quaternion)
        np.testing.assert_allclose(rotation, basis, rtol=0, atol=1e-15)
        for invalid in (np.eye(2), np.diag([-1., 2., 2.]), np.diag([1., 1., 3.]), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                principal_axes(invalid)

    def test_restoration_caller_model_preservation_and_clock_guard(self):
        original = model_module.load_trackstand_model(c.DEFAULT_MJCF, physics_hz=1200)
        original_hashes = {name: hashlib.sha256(getattr(original, name).tobytes()).hexdigest()
                           for name in dir(original) if isinstance(getattr(original, name), np.ndarray)}
        for profile in PROFILES:
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with patched_v2_environment(profile):
                    BikeBalanceEnv(model=original, seed=42, enable_dr=True, physics_hz=1200)
                    raise RuntimeError("intentional")
            self.assertIs(BikeBalanceEnv.__init__, self.originals[0])
            self.assertIs(BikeBalanceEnv._apply_dr_episode, self.originals[1])
        for name, expected in original_hashes.items():
            self.assertEqual(hashlib.sha256(getattr(original, name).tobytes()).hexdigest(), expected, name)
        with self.assertRaises(ValueError):
            with patched_v2_environment("unregistered"):
                pass
        with self.assertRaisesRegex(ValueError, "1200-Hz"):
            with patched_v2_environment("isaac_runtime_inertia"):
                BikeBalanceEnv(model=original, physics_hz=800)
        self.assertIs(BikeBalanceEnv.__init__, self.originals[0])
        self.assertIs(BikeBalanceEnv._apply_dr_episode, self.originals[1])

    def test_protected_inputs_unchanged(self):
        for relative, expected in self.protected.items():
            self.assertEqual(digest(ROOT / relative), expected, relative)
        RESULTS["protected_files_checked"] = len(self.protected)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    RESULTS.update(completed=result.result.wasSuccessful(), tests_run=result.result.testsRun,
                   failures=len(result.result.failures), errors=len(result.result.errors),
                   test_sha256=digest(Path(__file__)))
    (HERE / "runtime_inertia_validation.json").write_text(json.dumps(RESULTS, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
