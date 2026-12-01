"""자동 성공 판정 시험: 세 조건이 각각 결과를 바꾸는지 확인한다."""

from __future__ import annotations

import unittest

import numpy as np

from il_mujoco.env import EnvConfig, PickPlaceEnv


class TestSuccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PickPlaceEnv(EnvConfig(render=False, seed=5))
        cls.tray = None

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        self.env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0, settle_steps=150)
        self.tray = self.env.tray_center.copy()

    def test_start_state_is_not_success(self):
        info = self.env.evaluate_success()
        self.assertFalse(info["success"])
        self.assertFalse(info["inside"])
        self.assertTrue(info["resting"])  # 책상 위에 놓여 있으므로 '놓임'은 참이다
        self.assertTrue(info["released"])  # 그리퍼는 열려 있고 큐브에서 멀리 떨어져 있다

    def test_cube_in_tray_with_gripper_away_succeeds(self):
        # 큐브를 트레이 안에 직접 놓고, 팔은 대기 자세(손끝이 멀리)에서 그리퍼를 연다.
        self.env.set_cube_pose((self.tray[0], self.tray[1]), 0.0)
        action = self.env.home_q.copy()
        action[5] = 0.028
        self.env.hold(action, 40)
        info = self.env.evaluate_success()
        self.assertTrue(info["inside"], info["metrics"])
        self.assertTrue(info["resting"], info["metrics"])
        self.assertTrue(info["released"], info["metrics"])
        self.assertTrue(info["success"])
        self.assertGreater(info["metrics"]["cube_xy_error"], -1.0)
        self.assertLess(info["metrics"]["cube_xy_error"], 0.005)

    def test_cube_outside_tray_fails(self):
        self.env.set_cube_pose((0.21, 0.0), 0.0)
        action = self.env.home_q.copy()
        action[5] = 0.028
        self.env.hold(action, 40)
        info = self.env.evaluate_success()
        self.assertFalse(info["inside"])
        self.assertFalse(info["success"])

    def test_cube_in_the_air_fails_resting(self):
        self.env.set_cube_pose((self.tray[0], self.tray[1]), 0.0, z=0.100)
        info = self.env.evaluate_success()
        self.assertFalse(info["resting"])
        self.assertFalse(info["success"])

    def test_gripper_still_holding_fails_released(self):
        # 큐브를 손끝 바로 아래에 두면 '분리' 조건이 거짓이 된다.
        tcp = self.env.tcp_pos
        self.env.set_cube_pose((tcp[0], tcp[1]), 0.0, z=max(tcp[2] - 0.030, 0.015))
        action = self.env.home_q.copy()
        action[5] = 0.0  # 그리퍼를 닫은 채로 둔다
        self.env.hold(action, 5)
        info = self.env.evaluate_success()
        self.assertLess(info["metrics"]["tcp_cube_distance"], 0.055 + 1e-6)
        self.assertFalse(info["released"])
        self.assertFalse(info["success"])

    def test_thresholds_are_consistent_with_scene(self):
        # 트레이 안쪽 반폭 40mm, 큐브 반폭 15mm이므로 중심 허용치 22mm는 안쪽에 들어간다.
        from il_mujoco.env import CUBE_HALF, SUCCESS_XY_TOL, TRAY_INNER_HALF

        self.assertLess(SUCCESS_XY_TOL, TRAY_INNER_HALF - CUBE_HALF + 0.012)
        info = self.env.evaluate_success()
        self.assertEqual(set(info), {"success", "inside", "resting", "released", "cube_pos", "tcp_pos", "gripper_opening", "step", "metrics"})
        self.assertTrue(np.isfinite(info["cube_pos"]).all())


if __name__ == "__main__":
    unittest.main()
