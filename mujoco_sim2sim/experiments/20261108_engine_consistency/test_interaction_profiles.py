"""Exact two-field, seed/reset, baseline and finite CPU checks for PGS/tau."""

import gc
import hashlib
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "mujoco_sim2sim/src"))
from newbike_mujoco_v2 import contract as c
from newbike_mujoco_v2.env import BikeBalanceEnv
from newbike_mujoco_v2.model import build_env_from_mjcf
from newbike_mujoco_v2.viewer_envs import ViewerEnvGroup
from interaction_profiles import PROFILES, patched_v2_environment


RESULTS = {"profiles": {}, "completed": False}
SEEDS = (42, 142, 242, 342)


def group(seed):
    first, _ = build_env_from_mjcf(c.DEFAULT_MJCF, seed, True, physics_hz=1200)
    return ViewerEnvGroup(first, 2, seed)


class InteractionTests(unittest.TestCase):
    def assert_exact_fields(self, env, native, profile):
        arrays, options = [], []
        for name in dir(native.model):
            before = getattr(native.model, name)
            if isinstance(before, np.ndarray):
                after = getattr(env.model, name)
                expected = before
                if profile != "baseline" and name == "geom_solref":
                    expected = before.copy()
                    expected[:, 0] = .02
                np.testing.assert_array_equal(after, expected, err_msg=name)
                if not np.array_equal(after, before):
                    arrays.append(name)
        for name in dir(native.model.opt):
            if name.startswith("_"):
                continue
            before, after = getattr(native.model.opt, name), getattr(env.model.opt, name)
            if isinstance(before, np.ndarray):
                np.testing.assert_array_equal(after, before, err_msg=f"opt.{name}")
            elif isinstance(before, (int, float)):
                expected = int(mujoco.mjtSolver.mjSOL_PGS) if profile != "baseline" and name == "solver" else before
                self.assertEqual(after, expected, f"opt.{name}")
                if after != before:
                    options.append(name)
        self.assertEqual(arrays, [] if profile == "baseline" else ["geom_solref"])
        self.assertEqual(options, [] if profile == "baseline" else ["solver"])
        for name in ("kp", "kd", "_limits", "_dr_mass0", "_dr_ipos0", "_dr_inertia0", "_dr_friction0",
                     "_dr_friction_buckets", "_com_isaac_to_mj", "_dr_body_ids", "_dr_geom_ids"):
            np.testing.assert_array_equal(getattr(env, name), getattr(native, name), err_msg=name)
        for name in ("physics_dt", "CTRL_DT", "integral_dt", "decimation", "integral_decimation",
                     "velocity_limit_mode", "reset_ranges", "STEER_SCALE", "DRIVE_SCALE", "MAX_STEPS"):
            self.assertEqual(getattr(env, name), getattr(native, name), name)
        self.assertEqual(env.integral.gain_nm_per_rad, native.integral.gain_nm_per_rad)
        self.assertEqual(env.enabled_terms, native.enabled_terms)

    def test_exact_two_fields_paired_resets_and_finite_coupling(self):
        self.assertEqual(set(PROFILES), {"baseline", "solver_pgs_contact_tau_020"})
        for profile in PROFILES:
            RESULTS["profiles"][profile] = {}
            for seed in SEEDS:
                with self.subTest(profile=profile, seed=seed):
                    native = group(seed)
                    with patched_v2_environment(profile) as configurations:
                        candidate = group(seed)
                        self.assertEqual(len(configurations), 2)
                        for env, reference in zip(candidate.envs, native.envs):
                            self.assert_exact_fields(env, reference, profile)
                        for _ in range(3):
                            np.testing.assert_array_equal(candidate.reset(), native.reset())
                            for env, reference in zip(candidate.envs, native.envs):
                                self.assert_exact_fields(env, reference, profile)
                                np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                                np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                                self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
                                self.assertEqual(set(env.dr), set(reference.dr))
                                for name in reference.dr:
                                    np.testing.assert_array_equal(env.dr[name], reference.dr[name], err_msg=name)
                        for action in ([.2, .15], [-.15, -.1], [.05, 0.], [-.05, .1]) * 2:
                            for env in candidate.envs:
                                obs, _ = env.step(action)
                                self.assertTrue(np.isfinite(obs).all())
                                for value in (env.data.qpos, env.data.qvel, env.physics_computed_torques,
                                              env.physics_torques, env.physics_drive_integral_nm):
                                    self.assertTrue(np.isfinite(value).all())
                                self.assertTrue((np.abs(env.physics_torques) <= env._limits + 1e-9).all())
                        warnings = [np.asarray(env.data.warning.number).tolist() for env in candidate.envs]
                        self.assertTrue(np.all(np.asarray(warnings) == 0))
                        for env in candidate.envs:
                            self.assertEqual(env._physics_steps, 192)
                            self.assertAlmostEqual(env.data.time, .16, places=14)
                        json.dumps(configurations, allow_nan=False)
                        RESULTS["profiles"][profile][str(seed)] = dict(
                            status="pass", paired_reset_rounds=3, environments=2,
                            model_changed_arrays=[] if profile == "baseline" else ["geom_solref[:,0]"],
                            option_changed_fields=[] if profile == "baseline" else ["solver"],
                            unchanged_contact_ratio=1.5, smoke_policy_steps_per_env=8,
                            warning_counts_per_env=warnings, configurations=configurations,
                        )
                    del native, candidate
                    gc.collect()

    def test_baseline_rollforward_identical(self):
        native = group(42)
        with patched_v2_environment("baseline"):
            candidate = group(42)
            np.testing.assert_array_equal(native.reset(), candidate.reset())
            for action in ([.2, -.1], [-.1, .2], [0., 0.], [.1, .1]):
                for env, reference in zip(candidate.envs, native.envs):
                    obs, done = env.step(action)
                    expected, expected_done = reference.step(action)
                    np.testing.assert_array_equal(obs, expected)
                    self.assertEqual(done, expected_done)
                    np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                    np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                    np.testing.assert_array_equal(env.physics_torques, reference.physics_torques)
                    self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
        RESULTS["baseline_identity"] = "2env x4policy steps bit-identical to unpatched"

    def test_restore_and_protected_hashes(self):
        original_init, original_dr = BikeBalanceEnv.__init__, BikeBalanceEnv._apply_dr_episode
        for profile in PROFILES:
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with patched_v2_environment(profile):
                    group(42)
                    self.assertIs(BikeBalanceEnv._apply_dr_episode, original_dr)
                    raise RuntimeError("intentional")
            self.assertIs(BikeBalanceEnv.__init__, original_init)
            self.assertIs(BikeBalanceEnv._apply_dr_episode, original_dr)
        with self.assertRaises(ValueError):
            with patched_v2_environment("unregistered"):
                pass
        protected = json.loads((HERE / "runtime_inertia_protected_manifest.json").read_text())
        for relative, expected in protected.items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected, relative)
        RESULTS["protected_files_checked"] = len(protected)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    RESULTS.update(completed=result.result.wasSuccessful(), tests_run=result.result.testsRun,
                   failures=len(result.result.failures), errors=len(result.result.errors), seeds=list(SEEDS),
                   helper_sha256=hashlib.sha256((HERE / "interaction_profiles.py").read_bytes()).hexdigest(),
                   test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   python=sys.version, mujoco=mujoco.__version__, numpy=np.__version__)
    (HERE / "interaction_validation.json").write_text(json.dumps(RESULTS, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
