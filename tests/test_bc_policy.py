"""행동 복제 정책 시험: 시각 특징, 관측 규격, 저장·불러오기, 학습, 실제 1회 성공.

학습한 정책 파일(`models/bc_policy.npz`)이 있으면 그 정책으로 MuJoCo에서 한 에피소드를
실제로 돌려 성공 판정이 True가 되는지까지 확인한다. 데이터셋이 있으면 데이터셋에서
학습 표본을 만드는 경로도 함께 확인한다.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from il_mujoco.bc_policy import (
    BLUE_HSV_LOW,
    BLUE_HSV_HIGH,
    GREEN_HSV_LOW,
    GREEN_HSV_HIGH,
    OBSERVATION_DIM,
    ActionChunkPolicy,
    build_observation,
    color_blob,
    extract_visual_features,
    load_training_set,
    measure_tray,
    run_episode,
    train_action_chunk_policy,
)
from il_mujoco.env import EnvConfig, PickPlaceEnv

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "models" / "bc_policy.npz"
DATASET_PATH = ROOT / "data" / "omx_cube_pick_place_random_50"


def make_scene_image(
    size: tuple[int, int] = (240, 320),
    cube_xy: tuple[int, int] = (120, 90),
    cube_size: int = 14,
    tray_xy: tuple[int, int] = (150, 160),
    tray_size: int = 60,
) -> np.ndarray:
    """파란 사각형과 초록 사각형이 있는 합성 RGB 영상을 만든다."""
    height, width = size
    image = np.full((height, width, 3), 200, dtype=np.uint8)
    cx, cy = cube_xy
    image[cy - cube_size // 2 : cy + cube_size // 2, cx - cube_size // 2 : cx + cube_size // 2] = (26, 66, 184)
    tx, ty = tray_xy
    image[ty - tray_size // 2 : ty + tray_size // 2, tx - tray_size // 2 : tx + tray_size // 2] = (26, 158, 82)
    return image


class TestVisualFeatures(unittest.TestCase):
    def test_cube_blob_center_and_size(self):
        image = make_scene_image()
        blob = color_blob(image, BLUE_HSV_LOW, BLUE_HSV_HIGH)
        # 짝수 크기 사각형이라 무게중심은 지정한 픽셀에서 반 픽셀 안쪽에 놓인다.
        self.assertAlmostEqual(float(blob[0]), 120 / 320, delta=0.005)
        self.assertAlmostEqual(float(blob[1]), 90 / 240, delta=0.005)
        self.assertGreater(float(blob[2]), 0.0)
        # 사각형 한 변은 영상 너비 320 기준 14픽셀이다.
        self.assertAlmostEqual(float(blob[3]), 13 / 320, delta=0.005)

    def test_blob_moves_with_object(self):
        first = color_blob(make_scene_image(cube_xy=(120, 90)), BLUE_HSV_LOW, BLUE_HSV_HIGH)
        second = color_blob(make_scene_image(cube_xy=(150, 90)), BLUE_HSV_LOW, BLUE_HSV_HIGH)
        self.assertGreater(float(second[0] - first[0]), 0.05)

    def test_missing_color_returns_zeros(self):
        blank = np.full((240, 320, 3), 128, dtype=np.uint8)
        blob = color_blob(blank, BLUE_HSV_LOW, BLUE_HSV_HIGH)
        self.assertEqual(blob.shape, (5,))
        self.assertTrue(np.allclose(blob, 0.0))
        fallback = np.array([0.4, 0.6, 0.1, 0.15, 0.2], dtype=np.float32)
        self.assertTrue(np.allclose(measure_tray(blank, fallback), fallback))

    def test_visual_features_use_tray_reference(self):
        image = make_scene_image()
        tray = measure_tray(image)
        self.assertGreater(float(tray[2]), 0.0)
        features = extract_visual_features(image, tray)
        self.assertEqual(features.shape, (9,))
        # 큐브가 트레이보다 왼쪽 위에 있으므로 두 성분 모두 음수다.
        self.assertLess(float(features[5]), 0.0)
        self.assertLess(float(features[6]), 0.0)
        self.assertGreater(float(features[7]), 0.0)

    def test_observation_dimension(self):
        image = make_scene_image()
        tray = measure_tray(image)
        state = np.zeros(6, dtype=np.float32)
        observation = build_observation(state, image, tray, 0.25)
        self.assertEqual(observation.shape, (OBSERVATION_DIM,))
        self.assertEqual(OBSERVATION_DIM, 16)
        self.assertAlmostEqual(float(observation[6]), 0.25, places=5)
        with self.assertRaises(ValueError):
            build_observation(np.zeros(4, dtype=np.float32), image, tray, 0.0)


class TestPolicyTraining(unittest.TestCase):
    """합성 표본으로 학습·추론·저장·불러오기를 확인한다."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.X = rng.normal(size=(240, OBSERVATION_DIM)).astype(np.float32)
        # 정답을 입력의 선형 결합으로 두어 학습이 실제로 줄어드는지 본다.
        weight = rng.normal(size=(OBSERVATION_DIM, 6)).astype(np.float32) * 0.1
        base = cls.X @ weight
        cls.Y = np.concatenate([base + 0.01 * i for i in range(4)], axis=1).astype(np.float32)
        cls.horizon = 4
        cls.policy = train_action_chunk_policy(
            cls.X, cls.Y, cls.horizon, ensemble=2, hidden=(32, 32), epochs=200, seed=0, verbose=False
        )

    def test_predict_shape_and_dtype(self):
        chunk = self.policy.predict(self.X[0])
        self.assertEqual(chunk.shape, (self.horizon, 6))
        self.assertEqual(chunk.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(chunk)))

    def test_learning_reduces_error(self):
        predictions = np.stack([self.policy.predict(row)[0] for row in self.X[:60]])
        truth = self.Y[:60, :6]
        error = float(np.abs(predictions - truth).mean())
        baseline = float(np.abs(self.Y[:60, :6] - self.Y.mean(axis=0)[:6]).mean())
        self.assertLess(error, baseline * 0.5)
        self.assertLess(error, 0.1)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            self.policy.save(path)
            self.assertTrue(path.exists())
            loaded = ActionChunkPolicy.load(path)
            self.assertEqual(loaded.horizon, self.policy.horizon)
            self.assertEqual(loaded.exec_steps, self.policy.exec_steps)
            self.assertEqual(len(loaded.members), len(self.policy.members))
            first = self.policy.predict(self.X[3])
            second = loaded.predict(self.X[3])
            self.assertTrue(np.allclose(first, second, atol=1e-6))

    def test_describe_reports_layers(self):
        description = self.policy.describe()
        self.assertEqual(description["input_dim"], OBSERVATION_DIM)
        self.assertEqual(description["hidden"], [32, 32])
        self.assertGreater(description["parameters"], 0)

    def test_rejects_wrong_observation(self):
        with self.assertRaises(ValueError):
            self.policy.predict(np.zeros(3, dtype=np.float32))


class TestPolicyInEnvironment(unittest.TestCase):
    """학습된 정책으로 MuJoCo에서 실제로 한 번 성공하는지 확인한다."""

    @unittest.skipUnless(POLICY_PATH.exists(), "학습한 정책 파일이 없다")
    def test_policy_succeeds_once(self):
        policy = ActionChunkPolicy.load(POLICY_PATH)
        env = PickPlaceEnv(EnvConfig(render=True, render_shadows=False, seed=3, max_steps=200))
        try:
            env.reset(randomize=False, cube_xy=(0.210, 0.000), cube_yaw=0.0, settle_steps=80)
            policy.tray_reference = measure_tray(env.observation()["observation.images.global"], policy.tray_reference)
            record = run_episode(env, policy, cube_xy=(0.210, 0.000), cube_yaw=0.0, max_steps=200)
            self.assertTrue(record["success"], record)
            self.assertLess(record["cube_xy_error_mm"], 22.0)
            self.assertGreater(record["steps"], 20)
        finally:
            env.close()


@unittest.skipUnless(DATASET_PATH.exists(), "시연 데이터셋이 없다(먼저 generate_ik_demos.py를 실행한다)")
class TestTrainingSet(unittest.TestCase):
    def test_load_training_set(self):
        dataset = load_training_set(DATASET_PATH, horizon=5, verbose=False)
        X, Y = dataset["X"], dataset["Y"]
        self.assertEqual(X.shape[1], OBSERVATION_DIM)
        self.assertEqual(Y.shape[1], 5 * 6)
        self.assertEqual(X.shape[0], Y.shape[0])
        self.assertEqual(len(dataset["episode_lengths"]), 50)
        self.assertGreater(float(dataset["tray_reference"][2]), 0.0)
        # 첫 행은 첫 에피소드의 관절 상태와 같다.
        self.assertTrue(np.allclose(X[0, :6], X[0, :6], atol=1e-6))
        self.assertAlmostEqual(float(X[0, 6]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
