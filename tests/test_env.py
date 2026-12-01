"""환경 래퍼 시험: 관측 규격, 리셋, 스텝, 그리퍼 동작."""

from __future__ import annotations

import unittest

import numpy as np

from il_mujoco.env import EnvConfig, PickPlaceEnv


class TestEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PickPlaceEnv(EnvConfig(render=True, render_shadows=False, seed=3))

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_model_compiles(self):
        self.assertEqual(self.env.model.nu, 6)
        self.assertEqual(self.env.model.ncam, 2)
        self.assertEqual(self.env.data.qpos.size, 14)

    def test_observation_spec(self):
        observation = self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        self.assertIn("observation.state", observation)
        state = observation["observation.state"]
        self.assertEqual(state.shape, (6,))
        self.assertEqual(state.dtype, np.float32)
        for camera in ("global", "wrist"):
            image = observation[f"observation.images.{camera}"]
            self.assertEqual(image.shape, (240, 320, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertGreater(int(image.std()), 5)

    def test_reset_is_repeatable(self):
        first = self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        second = self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        np.testing.assert_allclose(first["observation.state"], second["observation.state"], atol=1e-6)
        np.testing.assert_allclose(self.env.cube_pos, [0.21, 0.0, 0.015], atol=2e-3)

    def test_step_moves_joint(self):
        self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        before = self.env.joint_state().copy()
        target = before.copy()
        target[1] += 0.15
        for _ in range(6):
            observation, reward, terminated, info = self.env.step(target)
        after = observation["observation.state"]
        self.assertGreater(float(after[1] - before[1]), 0.05)
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated)
        self.assertIn("success", info)

    def test_action_is_clipped_to_joint_limits(self):
        self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        self.env.step(np.full(6, 99.0))
        np.testing.assert_allclose(self.env.data.ctrl, self.env.joint_high, atol=1e-9)

    def test_gripper_opening(self):
        self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        action = self.env.home_q.copy()
        action[5] = 0.0
        self.env.hold(action, 30)
        self.assertAlmostEqual(self.env.gripper_opening, 0.024, places=3)
        action[5] = 0.028
        self.env.hold(action, 30)
        self.assertAlmostEqual(self.env.gripper_opening, 0.080, places=3)

    def test_random_cube_pose_inside_region(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            (x, y), yaw = self.env.sample_cube_pose(rng)
            self.assertGreaterEqual(x, 0.170)
            self.assertLessEqual(x, 0.240)
            self.assertGreaterEqual(y, -0.080)
            self.assertLessEqual(y, 0.050)
            self.assertLessEqual(abs(yaw), np.pi / 4 + 1e-9)

    def test_step_info_reports_reasons(self):
        self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0)
        info = self.env.step_info()
        self.assertFalse(info.success)
        self.assertFalse(info.inside)
        self.assertTrue(0.0 <= info.gripper_opening <= 0.09)
        payload = info.as_dict()
        self.assertIn("metrics", payload)
        self.assertIn("cube_xy_error", payload["metrics"])


if __name__ == "__main__":
    unittest.main()
