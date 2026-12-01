"""CPU checks of compiled changes, paired native DR, patch lifetime and coupling.

Run from mujoco_sim2sim with:
  python3 experiments/20261108_engine_consistency/test_profiles.py -v
No policy rollout is performed. validation_results.json is evidence from these
short prescribed-action checks, not checkpoint performance.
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
from profiles import CYLINDER_MJCF, PROFILES, patched_v2_environment


CYLINDER_ARRAY_DIFFS = {
    "_sizes", "bvh_aabb", "dof_length", "geom_aabb", "geom_dataid", "geom_pos", "geom_quat",
    "geom_rbound", "geom_size", "geom_type", "mesh_extrema", "mesh_graph", "mesh_graphadr",
    "mesh_polyadr", "mesh_polymap", "mesh_polymapadr", "mesh_polymapnum", "mesh_polynormal",
    "mesh_polynum", "mesh_polyvert", "mesh_polyvertadr", "mesh_polyvertnum", "name_actuatoradr",
    "name_bodyadr", "name_excludeadr", "name_geomadr", "name_jntadr", "name_lightadr", "name_matadr",
    "name_meshadr", "name_texadr",
}
NATIVE_DR_KEYS = (
    "mass_scale", "com_offset", "com_offset_mj_body", "tire_friction", "tire_dynamic_friction", "bucket_ids",
    "steer_kp_scale", "steer_kv_scale", "drive_kp_scale", "drive_kv_scale", "gyro_bias", "accel_bias",
)
RESULTS = {"profiles": {}, "completed": False}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def diff_record(before, after):
    result = dict(before_shape=list(before.shape), after_shape=list(after.shape),
                  before_sha256=array_hash(before), after_sha256=array_hash(after))
    if before.shape == after.shape:
        indexes = np.argwhere(before != after)
        result["changed_entries"] = len(indexes)
        # Large mesh compiler tables are identified with hashes and counts;
        # effective geometry and every deliberate scalar change remain explicit.
        if len(indexes) <= 64:
            result["entries"] = [dict(index=index.tolist(), before=before[tuple(index)].item(),
                                      after=after[tuple(index)].item()) for index in indexes]
    return result


def group(seed=42, num_envs=2):
    first, _ = model_module.build_env_from_mjcf(c.DEFAULT_MJCF, seed, True, physics_hz=1200)
    return ViewerEnvGroup(first, num_envs, seed)


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.originals = (BikeBalanceEnv.__init__, BikeBalanceEnv._apply_dr_episode,
                         model_module.load_trackstand_model)
        cls.before = json.loads((HERE / "protected_manifest.json").read_text())
        cls.native = group()
        RESULTS.update(python=sys.version, executable=sys.executable, platform=platform.platform(),
                       mujoco=mujoco.__version__, numpy=np.__version__, seed=42,
                       environments_per_profile=2, reset_rounds_per_profile=3,
                       smoke_policy_steps_per_environment=8,
                       helper_sha256=digest(HERE / "profiles.py"))

    def assert_native_contract(self, env, native, profile):
        for field in ("kp", "kd", "_limits", "_dr_body_ids", "_dr_geom_ids", "_dr_friction_buckets",
                      "_com_isaac_to_mj", "_dr_mass0", "_dr_ipos0", "_dr_inertia0", "_dr_friction0"):
            np.testing.assert_array_equal(getattr(env, field), getattr(native, field), err_msg=f"{profile}:{field}")
        for field in ("physics_dt", "CTRL_DT", "integral_dt", "decimation", "integral_decimation",
                      "STEER_SCALE", "DRIVE_SCALE", "MAX_STEPS", "reset_ranges"):
            self.assertEqual(getattr(env, field), getattr(native, field), f"{profile}:{field}")
        self.assertEqual(env.integral.gain_nm_per_rad, native.integral.gain_nm_per_rad)
        self.assertEqual(env.enabled_terms, native.enabled_terms)
        self.assertEqual(env.velocity_limit_mode, "none" if profile == "velocity_none" else "project")

    def assert_model_diff(self, env, native, profile, after_reset=False):
        changed = {}
        for name in dir(native.model):
            before = getattr(native.model, name)
            if not isinstance(before, np.ndarray):
                continue
            actual = getattr(env.model, name)
            if not np.array_equal(before, actual):
                changed[name] = diff_record(before, actual)
            if profile == "cylinder":
                if name not in CYLINDER_ARRAY_DIFFS:
                    np.testing.assert_array_equal(actual, before, err_msg=f"{profile}:{name}")
                continue
            expected = before
            if name == "dof_solimp" and profile in ("rear_near_hard", "steer_near_hard", "both_near_hard"):
                expected = before.copy()
                for joint in PROFILES[profile]["joints"]:
                    expected[int(env.model.jnt_dofadr[env.model.joint(joint).id]), 0] = 0.9999
            elif name == "geom_solref" and profile in ("contact_tau_020", "contact_ratio_100"):
                expected = before.copy()
                expected[:, 0 if profile == "contact_tau_020" else 1] = 0.02 if profile == "contact_tau_020" else 1.
            elif name == "geom_friction" and profile == "dynamic_friction_proxy" and after_reset:
                expected = before.copy()
                expected[env._dr_geom_ids, 0] = env.dr["tire_dynamic_friction"]
            np.testing.assert_array_equal(actual, expected, err_msg=f"{profile}:{name}")
        options = {}
        expected_options = {
            "noslip_all": {"noslip_iterations": 10, "noslip_tolerance": 1e-10},
            "implicitfast": {"integrator": int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)},
            "implicit": {"integrator": int(mujoco.mjtIntegrator.mjINT_IMPLICIT)},
            "solver_cg": {"solver": int(mujoco.mjtSolver.mjSOL_CG)},
            "solver_pgs": {"solver": int(mujoco.mjtSolver.mjSOL_PGS)},
            "newton_iterations4": {"iterations": 4},
            "newton_iterations16": {"iterations": 16},
        }.get(profile, {})
        for name in dir(native.model.opt):
            if name.startswith("_"):
                continue
            before = getattr(native.model.opt, name)
            actual = getattr(env.model.opt, name)
            if isinstance(before, np.ndarray):
                np.testing.assert_array_equal(actual, before, err_msg=f"{profile}:opt.{name}")
            elif isinstance(before, (int, float)):
                self.assertEqual(actual, expected_options.get(name, before), f"{profile}:opt.{name}")
                if actual != before:
                    options[name] = dict(before=before, after=actual)
        return dict(model_arrays=changed, options=options)

    def test_registry_exactly_approved(self):
        self.assertEqual(set(PROFILES), {
            "baseline", "velocity_none", "cylinder", "rear_near_hard", "steer_near_hard", "both_near_hard",
            "noslip_all", "implicitfast", "implicit", "solver_cg", "solver_pgs", "newton_iterations4",
            "newton_iterations16", "contact_tau_020", "contact_ratio_100", "dynamic_friction_proxy",
        })
        json.dumps(PROFILES, allow_nan=False)

    def test_all_profiles_exact_fields_paired_resets_and_finite_coupling(self):
        # Fresh native reference for each case ensures reset round0 always starts
        # from exactly the same seed and unrandomized nominal model.
        for profile in PROFILES:
            with self.subTest(profile=profile):
                native = group()
                with patched_v2_environment(profile) as configurations:
                    candidate = group()
                    self.assertEqual(len(configurations), 2)
                    diffs = []
                    for env, reference in zip(candidate.envs, native.envs):
                        self.assert_native_contract(env, reference, profile)
                        diffs.append(self.assert_model_diff(env, reference, profile))
                    if profile == "cylinder":
                        self.assertEqual(set(diffs[0]["model_arrays"]), CYLINDER_ARRAY_DIFFS)
                        # Both wheel collisions are primitives; frames/inertials
                        # and all unrelated public arrays were checked above.
                        self.assertEqual(np.count_nonzero(candidate.envs[0].model.geom_type ==
                                                         int(mujoco.mjtGeom.mjGEOM_CYLINDER)), 2)
                    for episode in range(3):
                        obs_reference, obs = native.reset(), candidate.reset()
                        np.testing.assert_array_equal(obs, obs_reference, err_msg=f"{profile}:observation")
                        for index, (env, reference) in enumerate(zip(candidate.envs, native.envs)):
                            np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                            np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                            self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
                            for name in NATIVE_DR_KEYS:
                                np.testing.assert_array_equal(env.dr[name], reference.dr[name],
                                                              err_msg=f"{profile}:DR:{name}")
                            self.assert_model_diff(env, reference, profile, after_reset=True)
                            material = configurations[index]["material_applications"][-1]
                            self.assertEqual(material["episode_index"], episode)
                            self.assertEqual(material["bucket_ids"], reference.dr["bucket_ids"].tolist())
                            source = "tire_dynamic_friction" if profile == "dynamic_friction_proxy" else "tire_friction"
                            np.testing.assert_array_equal(env.model.geom_friction[env._dr_geom_ids, 0], env.dr[source])
                            floor = env.model.geom("floor").id
                            np.testing.assert_array_equal(env.model.geom_friction[floor], reference.model.geom_friction[floor])
                            if profile == "dynamic_friction_proxy":
                                self.assertEqual(env.dr["applied_tire_friction_source"], "sampled_dynamic_proxy")
                                np.testing.assert_array_equal(env.dr["applied_tire_friction"], env.dr[source])
                    warnings = []
                    # Nonzero, sign-changing normalized [steering, rear] actions
                    # exercise the full coupled bicycle and explicit controller.
                    actions = ([.2, .15], [-.15, -.1], [.05, .0], [-.05, .1]) * 2
                    for action in actions:
                        for env in candidate.envs:
                            observation, _ = env.step(np.asarray(action, dtype=np.float32))
                            self.assertTrue(np.isfinite(observation).all())
                            self.assertTrue(np.isfinite(env.data.qpos).all())
                            self.assertTrue(np.isfinite(env.data.qvel).all())
                            self.assertTrue(np.isfinite(env.physics_computed_torques).all())
                            self.assertTrue(np.isfinite(env.physics_drive_integral_nm).all())
                            self.assertTrue((np.abs(env.physics_torques) <= env._limits + 1e-9).all())
                    for env in candidate.envs:
                        self.assertEqual(env._physics_steps, 8 * 24)
                        self.assertAlmostEqual(env.data.time, 8 * .02, places=14)
                        warnings.append(np.asarray(env.data.warning.number).tolist())
                    self.assertTrue(np.all(np.asarray(warnings) == 0), f"{profile}:solver warnings {warnings}")
                    json.dumps(configurations, allow_nan=False)
                    RESULTS["profiles"][profile] = dict(
                        status="pass", constructor_diffs=diffs,
                        paired_reset_rounds=3, paired_environments=2,
                        smoke_policy_steps_per_env=8, smoke_physics_steps_per_env=192,
                        warning_counts_per_env=warnings,
                        configurations=copy.deepcopy(configurations),
                    )
                del native, candidate
                gc.collect()

    def test_baseline_rollforward_is_identical_to_unpatched(self):
        native = group()
        with patched_v2_environment("baseline"):
            candidate = group()
            np.testing.assert_array_equal(candidate.reset(), native.reset())
            for action in ([.2, -.1], [-.1, .2], [0., 0.], [.1, .1]):
                for env, reference in zip(candidate.envs, native.envs):
                    actual = env.step(action)
                    expected = reference.step(action)
                    np.testing.assert_array_equal(actual[0], expected[0])
                    self.assertEqual(actual[1], expected[1])
                    np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
                    np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
                    np.testing.assert_array_equal(env.physics_torques, reference.physics_torques)
                    self.assertEqual(env.rng.bit_generator.state, reference.rng.bit_generator.state)
        RESULTS["baseline_unpatched_rollforward"] = "4 policy steps x 2 envs bit-identical"

    def test_restore_normal_exception_nested_and_invalid(self):
        def assert_restored():
            self.assertIs(BikeBalanceEnv.__init__, self.originals[0])
            self.assertIs(BikeBalanceEnv._apply_dr_episode, self.originals[1])
            self.assertIs(model_module.load_trackstand_model, self.originals[2])
        for profile in PROFILES:
            with self.subTest(profile=profile):
                with self.assertRaisesRegex(RuntimeError, "intentional"):
                    with patched_v2_environment(profile):
                        raise RuntimeError("intentional")
                assert_restored()
        with patched_v2_environment("baseline"):
            outer = (BikeBalanceEnv.__init__, BikeBalanceEnv._apply_dr_episode, model_module.load_trackstand_model)
            with patched_v2_environment("cylinder"):
                pass
            self.assertEqual(outer, (BikeBalanceEnv.__init__, BikeBalanceEnv._apply_dr_episode,
                                     model_module.load_trackstand_model))
        assert_restored()
        with self.assertRaises(ValueError):
            with patched_v2_environment("unregistered"):
                pass
        assert_restored()
        RESULTS["patch_restoration"] = "normal, exception in each of 16 cases, nested scope, invalid profile"

    def test_shared_input_model_is_preserved_and_non_native_clock_rejected(self):
        original = model_module.load_trackstand_model(c.DEFAULT_MJCF, physics_hz=1200)
        before = original.dof_solimp.copy()
        with patched_v2_environment("rear_near_hard"):
            env = BikeBalanceEnv(model=original, seed=42, enable_dr=True, physics_hz=1200)
            self.assertEqual(env.model.dof_solimp[env._rear_dof, 0], .9999)
        np.testing.assert_array_equal(original.dof_solimp, before)
        with self.assertRaisesRegex(ValueError, "1200-Hz"):
            with patched_v2_environment("baseline"):
                BikeBalanceEnv(model=original, seed=42, enable_dr=True, physics_hz=800)
        # Override also works when velocity mode arrived positionally.
        with patched_v2_environment("velocity_none"):
            env = BikeBalanceEnv(None, None, 42, True, original, None, "project", 1200)
            self.assertEqual(env.velocity_limit_mode, "none")

    def test_protected_files_unchanged(self):
        self.assertTrue(CYLINDER_MJCF.is_file())
        for path, expected in self.before.items():
            self.assertEqual(digest(ROOT / path), expected, path)
        RESULTS["protected_files_checked"] = len(self.before)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    RESULTS["completed"] = result.result.wasSuccessful()
    RESULTS["tests_run"] = result.result.testsRun
    RESULTS["failures"] = len(result.result.failures)
    RESULTS["errors"] = len(result.result.errors)
    RESULTS["test_sha256"] = digest(Path(__file__))
    (HERE / "validation_results.json").write_text(json.dumps(RESULTS, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
