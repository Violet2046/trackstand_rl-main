"""V2 containment regressions for invalid physical/controller state and rewards."""

import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PACKAGE = "source.trackstand_rl.trackstand_rl.tasks.manager_based.trackstand"


@unittest.skipUnless(importlib.util.find_spec("isaaclab"), "Run with Isaac Lab Python")
class TestNumericsV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gymnasium as gym
        import torch
        from isaaclab.envs.mdp.actions import JointEffortActionCfg

        cls.gym, cls.torch = gym, torch
        cls.JointEffortActionCfg = JointEffortActionCfg
        cls.numeric = importlib.import_module(f"{PACKAGE}.mdp.stationary.numerics")
        cls.legacy = importlib.import_module(f"{PACKAGE}.mdp.stationary.terminations")
        cls.rewards = importlib.import_module(f"{PACKAGE}.mdp.stationary.rewards")
        cls.observations = importlib.import_module(f"{PACKAGE}.mdp.stationary.observations")
        cls.events_mod = importlib.import_module(f"{PACKAGE}.mdp.stationary.events")

    def make_env(self):
        torch = self.torch
        raw = SimpleNamespace(
            root_pos_w=torch.zeros(4, 3), root_quat_w=torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1),
            root_link_lin_vel_w=torch.zeros(4, 3), root_link_ang_vel_w=torch.zeros(4, 3),
            joint_pos=torch.zeros(4, 3), root_lin_vel_b=torch.zeros(4, 3),
            root_ang_vel_b=torch.zeros(4, 3), joint_vel=torch.zeros(4, 3),
        )
        scene = type("Scene", (dict,), {})({"robot": SimpleNamespace(data=raw)})
        scene.env_origins = torch.zeros(4, 3)
        env = SimpleNamespace(scene=scene, wheel_net_angle=torch.zeros(4))
        return env, raw

    def test_invalid_pose_joint_and_velocity_are_detected_per_environment(self):
        torch = self.torch
        for field in ("root_pos_w", "root_quat_w", "joint_pos", "root_link_lin_vel_w", "root_link_ang_vel_w",
                      "root_lin_vel_b", "root_ang_vel_b", "joint_vel"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(field=field, value=value):
                    env, data = self.make_env()
                    getattr(data, field)[1, 0] = value
                    torch.testing.assert_close(self.numeric.nonfinite_or_extreme_state_v2(env),
                                               torch.tensor([False, True, False, False]))

    def test_zero_quaternion_is_rejected_without_rejecting_identity(self):
        env, data = self.make_env()
        data.root_quat_w[2] = 0.
        self.assertEqual(self.numeric.nonfinite_or_extreme_state_v2(env).tolist(), [False, False, True, False])

    def test_invalid_wheel_net_cannot_survive_as_hidden_state(self):
        # The torque channel keeps no controller memory, so the wheel-angle counter is the
        # only extra state a reset has to invalidate.
        env, _ = self.make_env()
        env.wheel_net_angle[3] = float("nan")
        self.assertEqual(self.numeric.nonfinite_or_extreme_state_v2(env).tolist(), [False, False, False, True])

    def test_normal_finite_states_and_extreme_speed_limits_match_previous_task(self):
        torch = self.torch
        env, data = self.make_env()
        data.root_lin_vel_b[0, 0], data.root_ang_vel_b[1, 1], data.joint_vel[2, 2] = 21., 51., 301.
        expected = self.legacy.nonfinite_or_extreme_state(env)
        torch.testing.assert_close(self.numeric.nonfinite_or_extreme_state_v2(env), expected)
        self.assertEqual(expected.tolist(), [True, True, True, False])
        # No finite observation caps or new speed/travel limits are added.
        data.root_lin_vel_b.zero_()
        data.root_ang_vel_b.zero_()
        data.joint_vel.zero_()
        data.joint_pos[:, 1] = 200.
        self.assertFalse(self.numeric.nonfinite_or_extreme_state_v2(env).any())

    def test_proxy_array_style_raw_buffers_are_supported(self):
        env, data = self.make_env()
        for field in ("root_pos_w", "root_quat_w", "joint_pos", "root_link_lin_vel_w", "root_link_ang_vel_w"):
            setattr(data, field, SimpleNamespace(torch=getattr(data, field)))
        data.joint_pos.torch[0, 0] = float("nan")
        self.assertEqual(self.numeric.nonfinite_or_extreme_state_v2(env).tolist(), [True, False, False, False])

    def make_observation_env(self, delay=None, frac=0.0):
        torch = self.torch
        quat = torch.tensor([[0., 0., 0., 1.]])
        asset = SimpleNamespace(
            data=SimpleNamespace(
                root_quat_w=SimpleNamespace(torch=quat),
                root_link_ang_vel_w=SimpleNamespace(torch=torch.zeros(1, 3)),
                root_link_lin_vel_w=SimpleNamespace(torch=torch.zeros(1, 3)),
                root_pos_w=torch.zeros(1, 3),
                joint_pos=torch.zeros(1, 2),
                joint_vel=torch.zeros(1, 2),
            ),
            find_joints=lambda name: ([0 if name == "steering_joint" else 1], None),
        )
        scene = type("Scene", (dict,), {})({"robot": asset})
        scene.env_origins = torch.zeros(1, 3)
        env = SimpleNamespace(scene=scene, device="cpu", num_envs=1, spawn_yaw=torch.zeros(1))
        if delay is not None:
            env._obs_delay = torch.tensor([delay], dtype=torch.long)
            env._obs_delay_frac = torch.tensor([frac], dtype=torch.float32)
            env._obs_max_delay = 3
            env._obs_needs_prime = torch.tensor([True])
            env._obs_buffer = None
        return env, quat

    def test_v2_observation_has_sixteen_channels_including_velocity_offset_and_heading(self):
        torch = self.torch
        env, quat = self.make_observation_env()
        env.scene.env_origins = torch.tensor([[1.0, 2.0, 0.0]])
        asset = env.scene["robot"]
        asset.data.root_link_lin_vel_w = SimpleNamespace(torch=torch.tensor([[0.3, -0.4, 0.0]]))
        asset.data.root_pos_w = torch.tensor([[1.2, 1.5, 0.0]])

        obs = self.observations.balance_imu_state_v2(env)

        self.assertEqual(tuple(obs.shape), (1, 16))
        torch.testing.assert_close(obs[0, 5:7], torch.tensor([6.0, -8.0]))
        torch.testing.assert_close(obs[0, 7:9], torch.tensor([2.0, -5.0]))
        # Heading is the last channel, so the existing 15 keep their positions.
        torch.testing.assert_close(obs[0, 15], torch.tensor(0.0))
        self.assertEqual(tuple(self.observations.balance_imu_state_v1(env).shape), (1, 11))

    def test_v2_observation_reports_the_odometry_estimate_not_the_truth(self):
        # The bike has no velocity or position sensor: when the env maintains the
        # deployed estimator's state, those channels must come from it.
        torch = self.torch
        env, quat = self.make_observation_env()
        env.scene["robot"].data.root_link_lin_vel_w = SimpleNamespace(torch=torch.tensor([[0.3, -0.4, 0.0]]))
        env.scene["robot"].data.root_pos_w = torch.tensor([[1.2, 1.5, 0.0]])
        env._odometry_velocity_m_s = torch.tensor([0.05])
        env._odometry_offset_m = torch.tensor([[0.01, -0.02]])

        obs = self.observations.balance_imu_state_v2(env)

        torch.testing.assert_close(obs[0, 5:7], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(obs[0, 7:9], torch.tensor([0.1, -0.2]))

    def test_physics_rate_heading_step_uses_the_euler_yaw_rate(self):
        torch = self.torch
        # Rolled 20 deg, level pitch: psi_dot = (q sin(roll) + r cos(roll)).
        roll = torch.tensor([0.34906585])
        half = roll / 2.0
        quat = torch.stack([torch.sin(half), torch.zeros(1), torch.zeros(1), torch.cos(half)], dim=-1)
        ang_vel_b = torch.tensor([[0.0, 0.30, 0.40]])  # q (pitch rate), r (yaw rate)
        dt = 1.0 / 1200.0

        updated = self.observations.step_heading_estimate(torch.zeros(1), quat, ang_vel_b, dt)

        expected = (0.30 * torch.sin(roll) + 0.40 * torch.cos(roll)) * dt
        torch.testing.assert_close(updated, expected, rtol=0, atol=1e-9)
        # Zero rate leaves the estimate untouched (a still bike does not drift).
        still = self.observations.step_heading_estimate(torch.tensor([0.7]), quat, torch.zeros(1, 3), dt)
        torch.testing.assert_close(still, torch.tensor([0.7]))

    def test_heading_channel_reads_the_env_estimate_and_wraps_it(self):
        torch = self.torch
        env, quat = self.make_observation_env()
        env._heading_est = torch.tensor([0.25])
        self.assertAlmostEqual(float(self.observations.balance_imu_state_v2(env)[0, 15]), 0.25, places=5)
        # Beyond +-pi the channel must stay continuous instead of jumping by 2*pi.
        env._heading_est = torch.tensor([3.3])
        self.assertAlmostEqual(float(self.observations.balance_imu_state_v2(env)[0, 15]), 3.3 - 2.0 * 3.141592653589793, places=4)



    def test_v2_observation_uses_per_environment_latency_buffer(self):
        torch = self.torch
        delayed_env, delayed_quat = self.make_observation_env(delay=1)
        current_env, current_quat = self.make_observation_env()
        observe = self.observations.balance_imu_state_v1

        initial = observe(delayed_env)
        observe(current_env)

        delayed_quat[0] = torch.tensor([0.04997917, 0., 0., 0.99875027])
        current_quat[0] = delayed_quat[0]
        delayed_first = observe(delayed_env)
        current_first = observe(current_env)
        torch.testing.assert_close(delayed_first, initial)

        delayed_quat[0] = torch.tensor([0.09983342, 0., 0., 0.99500417])
        current_quat[0] = delayed_quat[0]
        delayed_second = observe(delayed_env)
        observe(current_env)
        torch.testing.assert_close(delayed_second, current_first)

    def test_fractional_latency_interpolates_between_steps(self):
        torch = self.torch
        half_env, half_quat = self.make_observation_env(delay=0, frac=0.5)
        observe = self.observations.balance_imu_state_v1

        observe(half_env)
        half_quat[0] = torch.tensor([0.04997917, 0., 0., 0.99875027])
        blended = observe(half_env)

        # Half a step of delay is the mean of the two adjacent samples, which no
        # whole-step delay can express.
        whole_env, whole_quat = self.make_observation_env(delay=0)
        observe(whole_env)
        newest = observe(whole_env)
        whole_quat[0] = torch.tensor([0.04997917, 0., 0., 0.99875027])
        previous = observe(whole_env)
        torch.testing.assert_close(blended, 0.5 * (newest + previous))

    def test_v2_observation_latency_is_enabled_only_with_domain_randomization(self):
        cfg = self.gym.spec("Trackstand-Balance-v2").kwargs["env_cfg_entry_point"]()
        cfg.set_domain_randomization(False)
        self.assertIsNone(cfg.events.reset_observation_latency)

        cfg.set_domain_randomization(True)
        latency = cfg.events.reset_observation_latency
        self.assertIsNotNone(latency)
        self.assertEqual(latency.params, {"min_delay_ms": 5.0, "max_delay_ms": 20.0})

    def test_millisecond_latency_stays_within_one_policy_step(self):
        torch = self.torch
        env = SimpleNamespace(num_envs=8, device="cpu", step_dt=0.02)

        self.events_mod.reset_observation_latency(env, slice(None), min_delay_ms=5.0, max_delay_ms=20.0)

        self.assertEqual(env._obs_max_delay, 1)  # 20 ms at a 20 ms policy step
        self.assertTrue(bool(((env._obs_delay >= 0) & (env._obs_delay <= 1)).all()))
        total = env._obs_delay.float() + env._obs_delay_frac
        self.assertTrue(bool((total >= 0.24).all()))
        self.assertTrue(bool((total <= 1.0 + 1e-6).all()))

    def test_finite_drift_reward_is_unchanged_and_invalid_position_yields_zero(self):
        torch = self.torch
        env, data = self.make_env()
        data.root_pos_w[:, 0] = torch.tensor([0., .1, .4, .5])
        expected = self.rewards.balance_drift_gaussian(env)
        torch.testing.assert_close(self.numeric.finite_balance_drift_gaussian(env), expected, rtol=0, atol=0)
        data.root_pos_w[1, 0], data.root_pos_w[2, 1] = float("nan"), float("inf")
        actual = self.numeric.finite_balance_drift_gaussian(env)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual[1:3].tolist(), [0., 0.])
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[3], expected[3])

    def test_fast_steer_time_penalty_converts_boolean_reward_to_float(self):
        torch = self.torch

        class JointVelocityProxy:
            def __init__(self, tensor):
                self.tensor = tensor

            @property
            def dtype(self):
                return type

            def __getitem__(self, index):
                return self.tensor[index]

        joint_vel = torch.tensor([[0.0, 12.1], [0.0, 12.0], [0.0, -13.0]])
        asset = SimpleNamespace(
            data=SimpleNamespace(joint_vel=JointVelocityProxy(joint_vel)),
            find_joints=lambda _: ([1], None),
        )
        env = SimpleNamespace(scene={"robot": asset})

        actual = self.rewards.balance_fast_steer_time_penalty(env)

        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, torch.tensor([-1.0, 0.0, -1.0]))

    def test_micro_motion_band_is_free_inside_the_allowance_and_keeps_gradient_beyond(self):
        torch = self.torch
        wheel = torch.tensor([0.0, 3.0, 7.24, 33.0, 61.6, -7.24])
        asset = SimpleNamespace(
            data=SimpleNamespace(joint_vel=wheel.unsqueeze(-1)),
            find_joints=lambda _: ([0], None),
        )
        env = SimpleNamespace(scene={"robot": asset}, device="cpu")

        actual = self.rewards.balance_micro_motion_band(env, target=3.0, drive_joint_name="rear_wheel_joint")

        torch.testing.assert_close(
            actual, torch.tensor([1.0, 1.0, 1.0 - 0.03 * 4.24, 0.1, 0.0, 1.0 - 0.03 * 4.24]), rtol=0, atol=1e-5
        )
        # The measured 7.24 rad/s mean now costs something instead of being ignored.
        self.assertLess(actual[2].item(), 1.0)

    def test_yaw_rate_penalty_is_bounded_symmetric_and_finite(self):
        torch = self.torch
        yaw_rate = torch.tensor(
            [0.0, 0.2618, -0.2618, 0.5236, -0.5236, 1.0, -1.0, float("nan"), float("inf"), -float("inf")]
        )
        raw = SimpleNamespace(root_link_ang_vel_w=torch.zeros(yaw_rate.numel(), 3))
        raw.root_link_ang_vel_w[:, 2] = yaw_rate
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=raw)})

        actual = self.rewards.balance_yaw_rate_penalty(env)

        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(((actual >= -1.0) & (actual <= 0.0)).all())
        torch.testing.assert_close(actual[:7], torch.tensor([0.0, -0.5, -0.5, -1.0, -1.0, -1.0, -1.0]))
        self.assertTrue(torch.equal(actual[7:], torch.full((3,), -1.0)))

    def test_linear_velocity_penalty_is_bounded_symmetric_and_finite(self):
        torch = self.torch
        speed_xy = torch.tensor(
            [
                [0.0, 0.0],
                [0.25, 0.0],
                [0.0, -0.25],
                [0.5, 0.0],
                [0.3, -0.4],  # 0.5 m/s diagonal
                [2.0, 0.0],
                [float("nan"), 0.0],
                [float("inf"), 0.0],
                [0.0, -float("inf")],
            ]
        )
        raw = SimpleNamespace(root_lin_vel_b=torch.cat([speed_xy, torch.zeros(9, 1)], dim=-1))
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=raw)})

        actual = self.rewards.balance_linear_velocity_penalty(env)

        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(((actual >= -1.0) & (actual <= 0.0)).all())
        torch.testing.assert_close(
            actual[:6], torch.tensor([0.0, -0.5, -0.5, -1.0, -1.0, -1.0]), rtol=0, atol=1e-6
        )
        self.assertTrue(torch.equal(actual[6:], torch.full((3,), -1.0)))

    def test_stationary_envelope_curriculum_tightens_to_the_authored_task_values(self):
        curriculums = importlib.import_module(f"{PACKAGE}.mdp.stationary.curriculums")
        drifted = SimpleNamespace(params={"max_dist": 0.5})
        yaw = SimpleNamespace(params={"limit_angle": 0.5236})
        terms = {"drifted": drifted, "yaw_deviation": yaw}
        env = SimpleNamespace(
            common_step_counter=0,
            episode_length_buf=self.torch.tensor([100, 300]),
            termination_manager=SimpleNamespace(get_term_cfg=terms.__getitem__),
        )
        ids = self.torch.tensor([0, 1])

        self.assertEqual(
            curriculums.schedule_stationary_envelope(env, ids, start_step=0, end_step=1000), 0.0
        )
        self.assertAlmostEqual(drifted.params["max_dist"], 1.2)
        self.assertAlmostEqual(yaw.params["limit_angle"], 1.0472)

        env.common_step_counter = 500
        self.assertAlmostEqual(
            curriculums.schedule_stationary_envelope(env, ids, start_step=0, end_step=1000), 0.5
        )
        self.assertAlmostEqual(drifted.params["max_dist"], 0.85)

        env.common_step_counter = 1000
        curriculums.schedule_stationary_envelope(env, ids, start_step=0, end_step=1000)
        self.assertAlmostEqual(drifted.params["max_dist"], 0.5)
        self.assertAlmostEqual(yaw.params["limit_angle"], 0.5236)

        env.common_step_counter = 5000
        self.assertEqual(
            curriculums.schedule_stationary_envelope(env, ids, start_step=0, end_step=1000), 1.0
        )
        self.assertAlmostEqual(drifted.params["max_dist"], 0.5)

    def test_stationary_envelope_is_performance_gated_by_default(self):
        curriculums = importlib.import_module(f"{PACKAGE}.mdp.stationary.curriculums")
        torch = self.torch
        drifted = SimpleNamespace(params={"max_dist": 0.5})
        yaw = SimpleNamespace(params={"limit_angle": 0.5236})
        terms = {"drifted": drifted, "yaw_deviation": yaw}

        def make_env(length_steps):
            return SimpleNamespace(
                common_step_counter=0,
                episode_length_buf=torch.tensor(length_steps),
                termination_manager=SimpleNamespace(get_term_cfg=terms.__getitem__),
            )

        # Far below the gate: several windows must leave the envelope untouched.
        weak = make_env([40, 50])
        weak_ids = torch.tensor([0, 1])
        for step in range(0, 4001, 800):
            weak.common_step_counter = step
            alpha = curriculums.schedule_stationary_envelope(weak, weak_ids)
        self.assertEqual(alpha, 0.0)
        self.assertAlmostEqual(drifted.params["max_dist"], 1.2)

        # Above the gate: progress accumulates instead of following the clock.
        drifted.params["max_dist"] = 0.5
        yaw.params["limit_angle"] = 0.5236
        strong = make_env([400, 500])
        strong_ids = torch.tensor([0, 1])
        seen = []
        for step in range(0, 8001, 800):
            strong.common_step_counter = step
            seen.append(curriculums.schedule_stationary_envelope(strong, strong_ids))
        self.assertGreater(seen[-1], 0.5)
        self.assertLessEqual(seen[-1], 1.0)
        self.assertAlmostEqual(drifted.params["max_dist"], 1.2 + seen[-1] * (0.5 - 1.2))

        # A whole-batch reset arrives as a slice, not an index tensor.
        drifted.params["max_dist"] = 0.5
        sliced = make_env([400, 500])
        sliced.common_step_counter = 800
        alpha = curriculums.schedule_stationary_envelope(sliced, slice(None))
        self.assertGreater(alpha, 0.0)

    def test_upright_shaping_gives_a_dense_gradient_inside_the_survival_band(self):
        torch = self.torch
        roll = torch.tensor([0.0, 0.0524, 0.1396, 0.2094, 0.4363, -0.1745])  # 0, 3, 8, 12, 25, -10 deg
        raw = SimpleNamespace(projected_gravity_b=torch.stack([torch.zeros(6), torch.sin(roll), torch.cos(roll)], dim=-1))
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=raw)})

        actual = self.rewards.balance_roll_shaping(env, sigma=0.1396)

        # Every lean is worth less than upright, so the gradient never vanishes
        # inside the band where survival pays a flat rate.
        self.assertTrue(((actual > 0.0) & (actual <= 1.0)).all())
        self.assertTrue(torch.all(actual[1:] < actual[0]))
        torch.testing.assert_close(
            actual, torch.tensor([1.0, 0.9321, 0.6064, 0.3245, 0.0076, 0.4577]), rtol=0, atol=1e-3
        )

    def test_upright_shaping_is_registered_only_in_v2(self):
        cfgs = [self.gym.spec(f"Trackstand-Balance-v{i}").kwargs["env_cfg_entry_point"]() for i in (0, 1, 2)]

        for cfg in cfgs[:2]:
            self.assertFalse(hasattr(cfg.rewards, "upright"))
        self.assertIs(cfgs[2].rewards.upright.func, self.rewards.balance_roll_shaping)
        self.assertEqual(cfgs[2].rewards.upright.weight, 2.0)
        self.assertEqual(cfgs[2].rewards.upright.params, {"sigma": 0.1396})
        # A micro-motion band pays for freezing the wheel, which a bike cannot afford:
        # training mean length fell 186 -> 158 steps once the policy learned to sit
        # still, so it must stay unregistered.
        self.assertFalse(hasattr(cfgs[2].rewards, "micro_motion"))
        # Chatter must cost real reward: the drive delta is a NORMALISED action, so
        # the inherited 6.28 scale hid a 33 sign-flips/s limit cycle.
        self.assertIs(cfgs[2].rewards.rate_penalty.func, self.rewards.balance_action_rate_penalty_norm)
        self.assertEqual(cfgs[2].rewards.rate_penalty.params, {"action_scales": (1.0, 1.0)})
        self.assertEqual(cfgs[2].rewards.rate_penalty.weight, 2.0)

    def test_yaw_rate_penalty_is_registered_only_in_v2(self):
        cfgs = [self.gym.spec(f"Trackstand-Balance-v{i}").kwargs["env_cfg_entry_point"]() for i in (0, 1, 2)]

        for cfg in cfgs[:2]:
            self.assertFalse(hasattr(cfg.rewards, "yaw_rate_penalty"))
            self.assertFalse(hasattr(cfg.rewards, "linear_velocity_penalty"))
            self.assertFalse(hasattr(cfg.rewards, "displacement_penalty"))
            self.assertFalse(hasattr(cfg.curriculum, "stationary_envelope"))
        self.assertIs(cfgs[2].rewards.yaw_rate_penalty.func, self.rewards.balance_yaw_rate_penalty)
        self.assertEqual(cfgs[2].rewards.yaw_rate_penalty.weight, 2.0)
        self.assertIs(cfgs[2].rewards.linear_velocity_penalty.func, self.rewards.balance_linear_velocity_penalty)
        self.assertEqual(cfgs[2].rewards.linear_velocity_penalty.weight, 5.0)
        self.assertIs(cfgs[2].rewards.displacement_penalty.func, self.numeric.finite_drift_penalty_quadratic)
        self.assertEqual(cfgs[2].rewards.displacement_penalty.weight, 5.0)
        self.assertEqual(cfgs[2].rewards.displacement_penalty.params, {"max_dist": 0.5})
        # Position keeping must out-earn merely staying upright in v2.
        self.assertEqual(cfgs[2].rewards.survival.weight, 5.0)
        self.assertEqual(cfgs[2].rewards.drift_gauss.weight, 2.0)
        self.assertIs(cfgs[2].rewards.yaw_band.func, self.rewards.balance_yaw_band)
        self.assertEqual(cfgs[2].rewards.yaw_band.weight, 5.0)
        self.assertIs(cfgs[2].rewards.heading_penalty.func, self.rewards.balance_heading_penalty_quadratic)
        self.assertEqual(cfgs[2].rewards.heading_penalty.weight, 5.0)
        self.assertEqual(cfgs[2].rewards.heading_penalty.params, {"limit_angle": 0.5236})
        self.assertIs(cfgs[2].rewards.wheel_slip.func, self.rewards.balance_wheel_slip_penalty)
        self.assertEqual(cfgs[2].rewards.wheel_slip.weight, 5.0)
        self.assertEqual(cfgs[2].rewards.wheel_slip.params,
                         {"wheel_radius_m": 0.0707, "speed_limit": 0.10, "max_ratio": 4.0})
        # The wheel_net termination is a cliff with no gradient; the dense penalty must
        # share its limit so both agree about where death is.
        self.assertIs(cfgs[2].rewards.wheel_net_penalty.func, self.rewards.balance_wheel_net_angle_penalty)
        self.assertEqual(cfgs[2].rewards.wheel_net_penalty.weight, 8.0)
        self.assertEqual(cfgs[2].rewards.wheel_net_penalty.params, {"limit_angle": 7.2})
        self.assertEqual(cfgs[2].terminations.wheel_net.params["limit_angle"], 7.2)
        self.assertFalse(hasattr(cfgs[1].rewards, "wheel_net_penalty"))
        self.assertFalse(hasattr(cfgs[1].rewards, "yaw_band"))
        self.assertEqual(cfgs[1].rewards.survival.weight, 5.0)
        self.assertEqual(cfgs[1].rewards.drift_gauss.weight, 2.0)
        self.assertIs(
            cfgs[2].curriculum.stationary_envelope.func,
            importlib.import_module(f"{PACKAGE}.mdp.stationary.curriculums").schedule_stationary_envelope,
        )
        self.assertIsNotNone(cfgs[2].curriculum.motor_speeds)

    def test_heading_penalty_is_dense_where_the_band_tail_is_flat(self):
        torch = self.torch
        env, quat = self.make_observation_env()
        env.spawn_yaw = torch.tensor([0.0])
        env.scene["robot"].data.root_pos_w = torch.zeros(1, 3)

        def penalty_for(yaw):
            half = yaw / 2.0
            quat[0] = torch.tensor([0., 0., torch.sin(torch.tensor(half)), torch.cos(torch.tensor(half))])
            return float(self.rewards.balance_heading_penalty_quadratic(env))

        self.assertAlmostEqual(penalty_for(0.0), 0.0, places=6)
        self.assertAlmostEqual(penalty_for(0.2618), -0.25, places=3)  # 15 deg
        self.assertAlmostEqual(penalty_for(0.3491), -0.4444, places=3)  # 20 deg
        self.assertAlmostEqual(penalty_for(0.5236), -1.0, places=3)  # the reset itself
        self.assertAlmostEqual(penalty_for(0.9), -1.0, places=3)  # clamped beyond it
        # 20 deg costs 0.13*(5.0*0.02)=0.013 per step here, versus 0.0006 from the band.
        self.assertLess(penalty_for(0.3491), -0.4)

    def test_wheel_slip_penalty_charges_spin_but_not_rolling(self):
        torch = self.torch
        radius, limit = 0.0707, 0.10
        # 2 rad/s at the rolling radius is 0.1414 m/s of surface speed.
        wheel_vel = torch.tensor([[2.0], [2.0], [2.0], [-0.05 / radius]])
        travel = torch.tensor([[2.0 * radius], [0.0], [-2.0 * radius], [-0.05]])
        asset = SimpleNamespace(
            data=SimpleNamespace(joint_vel=wheel_vel, root_lin_vel_b=torch.cat([travel, torch.zeros(4, 2)], dim=-1)),
            find_joints=lambda _: ([0], None),
        )
        env = SimpleNamespace(scene={"robot": asset})

        actual = self.rewards.balance_wheel_slip_penalty(
            env, wheel_radius_m=radius, speed_limit=limit, drive_joint_name="rear_wheel_joint"
        )

        self.assertAlmostEqual(float(actual[0]), 0.0, places=5)  # rolling: surface == travel
        self.assertAlmostEqual(float(actual[1]), -1.0, places=5)  # spinning in place: full slip
        self.assertAlmostEqual(float(actual[2]), -1.0, places=5)  # doubled slip distance
        # Rolling backwards is still rolling: 0.05 m/s and 0.5 rad/s agree.
        self.assertAlmostEqual(float(actual[3]), 0.0, places=5)

    def test_v2_steering_is_limited_to_the_human_trackstand_angle(self):
        cfgs = [self.gym.spec(f"Trackstand-Balance-v{i}").kwargs["env_cfg_entry_point"]() for i in (0, 1, 2)]
        # v1 keeps the full +-90 deg servo; v2 mirrors the 45 deg the literature uses.
        self.assertEqual(cfgs[1].actions.steering.scale, 1.57)
        self.assertEqual(cfgs[2].actions.steering.scale, 0.7854)
        self.assertEqual(cfgs[2].actions.steering.clip, {"steering_joint": (-0.7854, 0.7854)})

    def test_command_lag_suppresses_a_sampling_rate_buzz(self):
        torch = self.torch
        velocity_pi = importlib.import_module(f"{PACKAGE}.mdp.stationary.velocity_pi")
        lag = velocity_pi.first_order_lag

        # 50 ms lag at a 20 ms policy step: a unit step reaches 0.2857 first, not 1.
        previous = torch.zeros(1)
        first = lag(previous, torch.ones(1), 0.02, 0.05)
        torch.testing.assert_close(first, torch.tensor([0.2857]), rtol=0, atol=1e-3)
        self.assertGreater(float(lag(previous, torch.ones(1), 0.02, 0.0)), 0.99)  # tau=0 passes through

        # The pathologically alternating target the solved policy actually used
        # (+-1 every 20 ms) must decay to a small ripple instead of surviving.
        state = torch.zeros(1)
        peak = 0.0
        for step in range(40):
            state = lag(state, torch.ones(1) if step % 2 == 0 else -torch.ones(1), 0.02, 0.05)
            peak = max(peak, abs(float(state)))
        self.assertLess(peak, 0.32)

    def test_v2_drive_is_a_torque_channel(self):
        cfgs = [self.gym.spec(f"Trackstand-Balance-v{i}").kwargs["env_cfg_entry_point"]() for i in (0, 1, 2)]
        # Wang 2024: the trackstand mechanism lives at torque level. The action writes
        # the effort directly, so no velocity target, no PI, no command lag.
        self.assertTrue(cfgs[2].actions.drive.class_type.__name__.endswith("JointEffortAction"))
        self.assertEqual(cfgs[2].actions.drive.scale, 6.28)
        self.assertFalse(hasattr(cfgs[2].actions.drive, "command_lowpass_tau_s"))
        self.assertFalse(hasattr(cfgs[2].actions.drive, "integral_gain_nm_per_rad"))
        actuator = cfgs[2].scene.robot.actuators["drive"]
        self.assertEqual(actuator.stiffness, 0.0)
        self.assertEqual(actuator.damping, 0.0)  # pure torque: no hidden velocity loop

    def test_wheel_angle_hold_offset_pulls_against_accumulated_travel(self):
        torch = self.torch
        vel_pi = importlib.import_module(f"{PACKAGE}.mdp.stationary.velocity_pi")
        net_angle = torch.tensor([0.0, 1.0, -2.0])

        offset = vel_pi.wheel_angle_hold_offset(net_angle, 2.0)

        torch.testing.assert_close(offset, torch.tensor([0.0, -2.0, 4.0]))
        with self.assertRaises(ValueError):
            vel_pi.wheel_angle_hold_offset(net_angle, -1.0)

    def test_v2_rear_action_has_no_outer_wheel_angle_servo(self):
        cfg = self.gym.spec("Trackstand-Balance-v2").kwargs["env_cfg_entry_point"]()
        # The accumulated-wheel-angle servo belonged to the velocity channel; a torque
        # action has no target to offset, so the knob must be gone rather than zero.
        self.assertFalse(hasattr(cfg.actions.drive, "wheel_angle_gain_per_s"))

    def test_containment_overrides_are_v2_only_and_preserve_weights_limits_and_params(self):
        cfgs = [self.gym.spec(f"Trackstand-Balance-v{i}").kwargs["env_cfg_entry_point"]() for i in (0, 1, 2)]
        for cfg in cfgs[:2]:
            self.assertIs(cfg.terminations.diverged.func, self.legacy.nonfinite_or_extreme_state)
            self.assertIs(cfg.rewards.drift_gauss.func, self.rewards.balance_drift_gaussian)
        self.assertIs(cfgs[2].terminations.diverged.func, self.numeric.nonfinite_or_extreme_state_v2)
        self.assertIs(cfgs[2].rewards.drift_gauss.func, self.numeric.finite_balance_drift_gaussian)
        self.assertEqual(cfgs[2].terminations.diverged.params, cfgs[1].terminations.diverged.params)
        self.assertEqual(cfgs[2].rewards.drift_gauss.weight, 2.)
        self.assertEqual(cfgs[2].rewards.drift_gauss.params, {"sigma": .25})


if __name__ == "__main__":
    unittest.main()
