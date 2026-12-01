"""데이터셋 기록기와 검수 도구 시험: LeRobotDataset v3.0 규격을 지키는지 확인한다."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from il_mujoco.dataset_builder import LeRobotDatasetWriter, inspect_dataset, read_episode

TASK = "파란 큐브를 집어 초록 트레이에 놓는다"


def make_observation(rng, size=(240, 320)):
    height, width = size
    return {
        "observation.state": rng.normal(size=6).astype(np.float32),
        "observation.images.global": rng.integers(0, 256, (height, width, 3), dtype=np.uint8),
        "observation.images.wrist": rng.integers(0, 256, (height, width, 3), dtype=np.uint8),
    }


class TestDatasetWriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "dataset"
        rng = np.random.default_rng(0)
        writer = LeRobotDatasetWriter(cls.root, fps=10, task=TASK, overwrite=True)
        for episode in range(2):
            writer.start_episode(task=TASK)
            for frame in range(4):
                action = rng.normal(size=6).astype(np.float32)
                writer.add_frame(make_observation(rng), action)
            writer.save_episode()
        writer.finalize()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_directory_layout(self):
        for rel in (
            "meta/info.json",
            "meta/stats.json",
            "meta/tasks.parquet",
            "meta/episodes/chunk-000/file-000.parquet",
            "data/chunk-000/file-000.parquet",
            "videos/observation.images.global/chunk-000/file-000.mp4",
            "videos/observation.images.wrist/chunk-000/file-000.mp4",
        ):
            self.assertTrue((self.root / rel).exists(), rel)

    def test_info_matches_spec(self):
        info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["codebase_version"], "v3.0")
        self.assertEqual(info["total_episodes"], 2)
        self.assertEqual(info["total_frames"], 8)
        self.assertEqual(info["fps"], 10.0)
        self.assertEqual(info["splits"], {"train": "0:2"})
        self.assertEqual(info["data_path"], "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
        self.assertEqual(info["video_path"], "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        self.assertEqual(info["features"]["action"]["shape"], [6])
        self.assertEqual(info["features"]["observation.state"]["shape"], [6])
        self.assertEqual(info["features"]["observation.state"]["dtype"], "float32")
        self.assertEqual(info["features"]["observation.images.global"]["shape"], [240, 320, 3])
        self.assertEqual(info["features"]["observation.images.global"]["dtype"], "video")
        for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            self.assertIn(key, info["features"])

    def test_data_parquet_columns(self):
        import pyarrow.parquet as pq

        table = pq.read_table(self.root / "data" / "chunk-000" / "file-000.parquet")
        self.assertEqual(
            table.column_names,
            ["action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index"],
        )
        self.assertEqual(table.num_rows, 8)
        rows = table.to_pylist()
        self.assertEqual(len(rows[0]["action"]), 6)
        self.assertAlmostEqual(rows[0]["timestamp"], 0.0)
        self.assertAlmostEqual(rows[4]["timestamp"], 0.0)  # 두 번째 에피소드도 0부터 시작한다
        self.assertEqual(rows[4]["episode_index"], 1)
        self.assertEqual([row["index"] for row in rows], list(range(8)))

    def test_episode_metadata(self):
        import pyarrow.parquet as pq

        table = pq.read_table(self.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        rows = table.to_pylist()
        self.assertEqual(len(rows), 2)
        first = rows[0]
        self.assertEqual(first["episode_index"], 0)
        self.assertEqual(first["length"], 4)
        self.assertEqual(first["dataset_from_index"], 0)
        self.assertEqual(first["dataset_to_index"], 4)
        self.assertEqual(rows[1]["dataset_from_index"], 4)
        self.assertEqual(first["tasks"], [TASK])
        self.assertAlmostEqual(first["videos/observation.images.global/from_timestamp"], 0.0)
        self.assertAlmostEqual(first["videos/observation.images.global/to_timestamp"], 0.4)
        self.assertAlmostEqual(rows[1]["videos/observation.images.wrist/from_timestamp"], 0.4)
        self.assertEqual(len(first["stats/action/mean"]), 6)
        self.assertEqual(len(first["stats/observation.images.wrist/mean"]), 3)
        self.assertEqual(first["stats/episode_index/count"], [4])

    def test_stats_file(self):
        stats = json.loads((self.root / "meta" / "stats.json").read_text(encoding="utf-8"))
        for key in ("action", "observation.state", "observation.images.global", "timestamp"):
            self.assertIn(key, stats)
        self.assertEqual(len(stats["action"]["mean"]), 6)
        self.assertEqual(stats["action"]["count"], [8])
        # 이미지 통계는 채널별로 [[[값]]] 세 개다.
        self.assertEqual(len(stats["observation.images.global"]["mean"]), 3)
        self.assertGreaterEqual(stats["observation.images.global"]["max"][0][0][0], 0.5)

    def test_inspection_passes(self):
        report = inspect_dataset(self.root, check_video_frames=True)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["data_rows"], 8)
        self.assertEqual(report["episodes"], 2)
        self.assertEqual(report["videos"]["observation.images.global"]["frames"], 8)

    def test_read_episode_back(self):
        episode = read_episode(self.root, 1)
        self.assertEqual(episode["action"].shape, (4, 6))
        self.assertEqual(episode["observation.state"].shape, (4, 6))
        np.testing.assert_allclose(episode["timestamp"], np.arange(4) / 10.0, atol=1e-6)
        self.assertEqual(len(episode["images"]["observation.images.wrist"]), 4)
        self.assertEqual(episode["images"]["observation.images.wrist"][0].shape, (240, 320, 3))

    def test_wrong_state_dimension_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = LeRobotDatasetWriter(Path(tmp) / "bad", fps=10, task=TASK, cameras=())
            writer.start_episode()
            observation = {"observation.state": np.zeros(5, dtype=np.float32)}
            with self.assertRaises(ValueError):
                writer.add_frame(observation, np.zeros(6, dtype=np.float32))
            writer.close()

    def test_finalize_without_episode_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = LeRobotDatasetWriter(Path(tmp) / "empty", fps=10, task=TASK, cameras=())
            with self.assertRaises(RuntimeError):
                writer.finalize()


if __name__ == "__main__":
    unittest.main()
