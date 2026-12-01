"""역기구학·자세 계산 시험."""

from __future__ import annotations

import math
import unittest

import numpy as np

from il_mujoco.ik import (
    ARM_JOINT_NAMES,
    PoseIK,
    build_pick_place_plan,
    down_grasp_matrix,
    down_grasp_quat,
    mat_to_quat,
    quat_to_mat,
    rotvec_from_mats,
    rotation_about,
)


def load_model():
    import mujoco

    from il_mujoco.env import DEFAULT_SCENE

    return mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))


class TestRotationHelpers(unittest.TestCase):
    def test_quaternion_roundtrip(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            vec = rng.normal(size=3)
            axis = vec / np.linalg.norm(vec)
            angle = rng.uniform(-math.pi, math.pi)
            matrix = rotation_about(axis, angle)
            restored = quat_to_mat(mat_to_quat(matrix))
            np.testing.assert_allclose(restored, matrix, atol=1e-9)

    def test_down_grasp_matrix(self):
        for yaw in (-2.0, -0.6, 0.0, 0.75, 2.5):
            matrix = down_grasp_matrix(yaw)
            np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.det(matrix)), 1.0, places=12)
            # 손끝의 접근축(+x)이 연직 아래를 향한다.
            np.testing.assert_allclose(matrix @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-12)
            # 손가락이 벌어지는 축(+y)은 수평면 위에 있다.
            self.assertAlmostEqual(float((matrix @ np.array([0.0, 1.0, 0.0]))[2]), 0.0, places=12)

    def test_rotvec_direction(self):
        axis = np.array([0.3, -0.5, 0.81])
        axis /= np.linalg.norm(axis)
        for angle in (0.0, 0.1, 0.7, 2.5):
            target = rotation_about(axis, angle)
            vec = rotvec_from_mats(np.eye(3), target)
            self.assertAlmostEqual(float(np.linalg.norm(vec)), abs(angle), places=6)
            if angle > 0:
                np.testing.assert_allclose(vec / np.linalg.norm(vec), axis, atol=1e-6)


class TestSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.ik = PoseIK(cls.model)
        cls.seed = np.array([0.0, 0.95, -1.55, -0.95, 0.0, 0.024])

    def test_reaches_task_poses(self):
        poses = [
            ((0.210, 0.000, 0.024), 0.0),
            ((0.170, 0.050, 0.024), 0.6),
            ((0.240, -0.070, 0.024), -0.7),
            ((0.260, -0.180, 0.031), 0.0),
            ((0.210, 0.000, 0.140), 0.0),
        ]
        for position, yaw in poses:
            result = self.ik.solve(np.array(position), down_grasp_quat(yaw), q_init=self.seed)
            with self.subTest(position=position, yaw=yaw):
                self.assertTrue(result.converged, f"pos={result.pos_error:.5f} rot={result.rot_error:.5f}")
                self.assertLess(result.pos_error, 1e-3)
                self.assertLess(result.rot_error, 1e-2)

    def test_joint_limits_respected(self):
        result = self.ik.solve(np.array([0.170, -0.080, 0.024]), down_grasp_quat(-0.8), q_init=self.seed)
        self.assertTrue(np.all(result.q >= self.ik.lower - 1e-9))
        self.assertTrue(np.all(result.q <= self.ik.upper + 1e-9))
        self.assertEqual(result.q.size, len(ARM_JOINT_NAMES))

    def test_unreachable_target_reports_residual(self):
        result = self.ik.solve(np.array([1.200, 0.000, 0.400]), down_grasp_quat(0.0), q_init=self.seed)
        self.assertFalse(result.converged)
        self.assertGreater(result.pos_error, 0.1)

    def test_joint_path_interpolation(self):
        start = np.zeros(6)
        goal = np.array([0.5, 0.2, -0.3, 0.1, 0.4, 0.0])
        path = self.ik.interpolate_joint_path(start, goal, 8)
        self.assertEqual(path.shape, (9, 6))
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], goal)


class TestPlan(unittest.TestCase):
    def test_plan_shape(self):
        plan = build_pick_place_plan((0.21, 0.0), 0.0, (0.26, -0.18))
        names = [waypoint.name for waypoint in plan]
        self.assertEqual(
            names,
            ["approach", "descend", "close", "lift", "transfer", "lower", "release", "retreat", "return"],
        )
        self.assertEqual(plan[0].grip, 0.028)
        self.assertEqual(plan[2].grip, 0.0)
        self.assertEqual(plan[6].grip, 0.028)
        self.assertIsNone(plan[-1].pos)
        self.assertTrue(all(waypoint.steps > 0 for waypoint in plan))

    def test_grasp_and_place_positions(self):
        plan = build_pick_place_plan((0.20, 0.03), 0.4, (0.26, -0.18))
        np.testing.assert_allclose(plan[1].pos[:2], [0.20, 0.03])
        np.testing.assert_allclose(plan[5].pos[:2], [0.26, -0.18])
        # 파지 지점은 큐브 높이, 적재 지점은 트레이 바닥 위이므로 접근 높이보다 둘 다 낮다.
        self.assertLess(plan[1].pos[2], plan[0].pos[2])
        self.assertLess(plan[5].pos[2], plan[4].pos[2])


if __name__ == "__main__":
    unittest.main()
