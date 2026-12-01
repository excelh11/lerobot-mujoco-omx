"""에피소드를 LeRobotDataset v3.0 규격으로 기록하고 검수하는 유틸리티.

`lerobot-record`가 만드는 폴더 구조와 메타데이터를 그대로 따라간다.

    meta/info.json                       피처 정의, fps, 전체 길이, 경로 규칙
    meta/stats.json                      피처별 min/max/mean/std/count
    meta/tasks.parquet                   자연어 과제 설명과 정수 id
    meta/episodes/chunk-000/file-000.parquet   에피소드 경계와 구간별 통계
    data/chunk-000/file-000.parquet      프레임 단위 state/action
    videos/<카메라>/chunk-000/file-000.mp4     카메라별 영상(에피소드를 이어 붙임)

v3.0은 에피소드마다 파일을 만들지 않고, 여러 에피소드를 큰 파일 하나에 이어 붙인 뒤
메타데이터의 구간 정보(`dataset_from_index`, `videos/.../from_timestamp`)로 잘라 쓴다.
이 모듈도 같은 방식으로 기록한다.

    from il_mujoco.dataset_builder import LeRobotDatasetWriter

    writer = LeRobotDatasetWriter("data/omx_cube_pick_place_50", fps=10, task="...")
    writer.start_episode()
    writer.add_frame(observation, action)
    writer.save_episode()
    writer.finalize()
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # 영상 인코딩은 imageio-ffmpeg가 있을 때만 필요하다.
    import imageio.v2 as imageio
except Exception:  # pragma: no cover - 선택 의존성
    imageio = None

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - 선택 의존성
    pa = None
    pq = None

CODEBASE_VERSION = "v3.0"
DEFAULT_TASK = "파란 큐브를 집어 초록 트레이에 놓는다"
CHUNK_SIZE = 1000

_PANDAS_META_DATA = (
    '{"index_columns": [], "column_indexes": [], "columns": [%s], '
    '"creator": {"library": "pyarrow", "version": "21.0.0"}, "pandas_version": "2.3.1"}'
)
_PANDAS_META_TASKS = (
    '{"index_columns": ["__index_level_0__"], "column_indexes": [{"name": null, "field_name": null, '
    '"pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}], '
    '"columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", '
    '"numpy_type": "int64", "metadata": null}, {"name": null, "field_name": "__index_level_0__", '
    '"pandas_type": "unicode", "numpy_type": "object", "metadata": null}], '
    '"creator": {"library": "pyarrow", "version": "21.0.0"}, "pandas_version": "2.3.1"}'
)


def _require_parquet() -> None:
    if pa is None or pq is None:
        raise RuntimeError("Parquet 기록에는 pyarrow가 필요하다: pip install pyarrow")


def _pandas_metadata(columns: list[tuple[str, str]]) -> bytes:
    """pandas가 붙이는 것과 같은 형태의 스키마 메타데이터를 만든다."""
    entries = []
    for name, pandas_type in columns:
        entries.append(
            f'{{"name": "{name}", "field_name": "{name}", "pandas_type": "{pandas_type}", '
            f'"numpy_type": "{"object" if pandas_type.startswith("list") else pandas_type}", "metadata": null}}'
        )
    return (_PANDAS_META_DATA % ", ".join(entries)).encode()


@dataclass
class EpisodeStats:
    """에피소드 하나의 요약."""

    episode_index: int
    length: int
    from_index: int
    to_index: int
    task: str
    state: np.ndarray
    action: np.ndarray
    timestamps: np.ndarray
    frame_index: np.ndarray
    image_stats: dict = field(default_factory=dict)


class LeRobotDatasetWriter:
    """LeRobotDataset v3.0 형식으로 에피소드를 쌓는 기록기."""

    def __init__(
        self,
        root: str | Path,
        fps: float = 10.0,
        task: str = DEFAULT_TASK,
        robot_type: str = "omx_follower",
        cameras: tuple[str, ...] = ("global", "wrist"),
        image_size: tuple[int, int] = (240, 320),
        state_names: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper"),
        state_dim: int = 6,
        video_codec: str = "libx264",
        overwrite: bool = True,
    ) -> None:
        _require_parquet()
        self.root = Path(root)
        if self.root.exists() and overwrite:
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.task = task
        self.robot_type = robot_type
        self.cameras = tuple(cameras)
        self.image_size = tuple(int(v) for v in image_size)
        self.state_names = tuple(state_names)
        self.state_dim = int(state_dim)
        self.video_codec = video_codec
        self.overwrite = overwrite

        self._frames: list[dict] = []
        self._episodes: list[EpisodeStats] = []
        self._tasks: list[str] = [task]
        self._writers: dict[str, object] = {}
        self._total_frames = 0
        self._closed = False
        self._finalized = False
        self._video_rows: list[dict] = []

        (self.root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        for camera in self.cameras:
            (self.root / "videos" / f"observation.images.{camera}" / "chunk-000").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- 에피소드
    def start_episode(self, task: str | None = None) -> None:
        if self._frames:
            raise RuntimeError("이전 에피소드를 저장하지 않고 새 에피소드를 시작했다.")
        if task and task not in self._tasks:
            self._tasks.append(task)
        self._current_task = task or self.task
        self._image_acc = {
            f"observation.images.{camera}": {
                "min": None,
                "max": None,
                "sum": np.zeros(3, dtype=np.float64),
                "sumsq": np.zeros(3, dtype=np.float64),
                "pixels": 0.0,
            }
            for camera in self.cameras
        }

    def add_frame(self, observation: dict, action: np.ndarray) -> None:
        if not hasattr(self, "_current_task"):
            raise RuntimeError("start_episode()를 먼저 호출해야 한다.")
        state = np.asarray(observation["observation.state"], dtype=np.float32).reshape(-1)
        if state.size != self.state_dim:
            raise ValueError(f"observation.state 차원이 {state.size}이다(기대값 {self.state_dim}).")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != self.state_dim:
            raise ValueError(f"action 차원이 {action.size}이다(기대값 {self.state_dim}).")
        images = {}
        for camera in self.cameras:
            key = f"observation.images.{camera}"
            if key not in observation:
                raise KeyError(f"관측에 {key}가 없다.")
            image = np.asarray(observation[key])
            if image.shape[:2] != self.image_size:
                raise ValueError(f"{key} 크기가 {image.shape[:2]}이다(기대값 {self.image_size}).")
            if image.dtype != np.uint8:
                image = image.astype(np.uint8)
            images[key] = image
            flat = image.reshape(-1, 3)
            acc = self._image_acc[key]
            frame_min = flat.min(axis=0)
            frame_max = flat.max(axis=0)
            acc["min"] = frame_min if acc["min"] is None else np.minimum(acc["min"], frame_min)
            acc["max"] = frame_max if acc["max"] is None else np.maximum(acc["max"], frame_max)
            acc["sum"] += flat.sum(axis=0, dtype=np.float64)
            acc["sumsq"] += np.square(flat, dtype=np.float32).sum(axis=0, dtype=np.float64)
            acc["pixels"] += float(flat.shape[0])
        self._frames.append({"state": state, "action": action, "images": images})

    def current_length(self) -> int:
        return len(self._frames)

    @property
    def last_length(self) -> int:
        """방금 저장한 에피소드의 프레임 수."""
        return self._episodes[-1].length if self._episodes else 0

    def save_episode(self) -> int:
        if not self._frames:
            raise RuntimeError("기록된 프레임이 없다.")
        index = len(self._episodes)
        length = len(self._frames)
        states = np.stack([f["state"] for f in self._frames])
        actions = np.stack([f["action"] for f in self._frames])
        timestamps = np.arange(length, dtype=np.float32) / self.fps
        from_index = self._total_frames
        to_index = from_index + length

        image_stats = {}
        for camera in self.cameras:
            key = f"observation.images.{camera}"
            acc = self._image_acc[key]
            pixels = max(acc["pixels"], 1.0)
            image_stats[key] = {
                "min": acc["min"].astype(np.float64) / 255.0,
                "max": acc["max"].astype(np.float64) / 255.0,
                "sum": acc["sum"] / 255.0,
                "sumsq": acc["sumsq"] / (255.0**2),
                "pixels": acc["pixels"],
            }
            self._append_video(key, self._frames, camera)

        self._episodes.append(
            EpisodeStats(
                episode_index=index,
                length=length,
                from_index=from_index,
                to_index=to_index,
                task=self._current_task,
                state=states,
                action=actions,
                timestamps=timestamps,
                frame_index=np.arange(length, dtype=np.int64),
                image_stats=image_stats,
            )
        )
        self._total_frames = to_index
        self._frames = []
        self._current_task = None
        return index

    def clear_episode(self) -> None:
        """마음에 들지 않는 에피소드를 버린다."""
        self._frames = []
        self._current_task = None

    # --------------------------------------------------------------- 영상
    def _append_video(self, key: str, frames: list[dict], camera: str) -> None:
        if imageio is None:
            raise RuntimeError("영상 기록에는 imageio와 imageio-ffmpeg가 필요하다.")
        writer = self._writers.get(key)
        if writer is None:
            path = self.root / "videos" / key / "chunk-000" / "file-000.mp4"
            writer = imageio.get_writer(
                str(path),
                fps=self.fps,
                codec=self.video_codec,
                pixelformat="yuv420p",
                ffmpeg_log_level="error",
                output_params=["-pix_fmt", "yuv420p"],
            )
            self._writers[key] = writer
        for frame in frames:
            writer.append_data(np.ascontiguousarray(frame["images"][key]))

    def _close_writers(self) -> None:
        for writer in self._writers.values():
            try:
                writer.close()
            except Exception:
                pass
        self._writers = {}

    # ------------------------------------------------------------- 메타데이터
    def _visual_features(self) -> dict:
        h, w = self.image_size
        features = {}
        for camera in self.cameras:
            features[f"observation.images.{camera}"] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": h,
                    "video.width": w,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": self.fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }
        return features

    def _scalar_feature(self, dtype: str, shape: list[int], names: list[str] | None = None) -> dict:
        feature = {"dtype": dtype, "shape": shape}
        if names is not None:
            feature["names"] = names
        feature["fps"] = self.fps
        return feature

    def build_info(self) -> dict:
        total_episodes = len(self._episodes)
        features = {
            "action": self._scalar_feature("float32", [self.state_dim], list(f"{n}.pos" for n in self.state_names)),
            "observation.state": self._scalar_feature("float32", [self.state_dim], list(f"{n}.pos" for n in self.state_names)),
        }
        features.update(self._visual_features())
        for name in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            dtype = "float32" if name == "timestamp" else "int64"
            features[name] = self._scalar_feature(dtype, [1])
        total_frames = int(sum(e.length for e in self._episodes))
        data_files = list((self.root / "data").rglob("*.parquet"))
        video_files = list((self.root / "videos").rglob("*.mp4"))
        return {
            "codebase_version": CODEBASE_VERSION,
            "robot_type": self.robot_type,
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": len(self._tasks),
            "chunks_size": CHUNK_SIZE,
            "fps": self.fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
            "data_files_size_in_mb": round(sum(p.stat().st_size for p in data_files) / 1e6, 3),
            "video_files_size_in_mb": round(sum(p.stat().st_size for p in video_files) / 1e6, 3),
        }

    def build_stats(self) -> dict:
        if not self._episodes:
            return {}
        actions = np.concatenate([e.action for e in self._episodes]).astype(np.float64)
        states = np.concatenate([e.state for e in self._episodes]).astype(np.float64)
        timestamps = np.concatenate([e.timestamps for e in self._episodes]).astype(np.float64).reshape(-1, 1)
        frame_index = np.concatenate([e.frame_index for e in self._episodes]).astype(np.float64).reshape(-1, 1)
        episode_index = np.concatenate(
            [np.full(e.length, e.episode_index, dtype=np.float64) for e in self._episodes]
        ).reshape(-1, 1)
        index = np.arange(len(actions), dtype=np.float64).reshape(-1, 1)
        task_index = np.zeros((len(actions), 1), dtype=np.float64)
        stats = {
            "action": _vector_stats(actions, axis=0),
            "observation.state": _vector_stats(states, axis=0),
            "timestamp": _vector_stats(timestamps, axis=0),
            "frame_index": _vector_stats(frame_index, axis=0),
            "episode_index": _vector_stats(episode_index, axis=0),
            "index": _vector_stats(index, axis=0),
            "task_index": _vector_stats(task_index, axis=0),
        }
        for camera in self.cameras:
            key = f"observation.images.{camera}"
            pixel_sum = sum(e.image_stats[key]["sum"] for e in self._episodes)
            pixel_sumsq = sum(e.image_stats[key]["sumsq"] for e in self._episodes)
            pixels = sum(e.image_stats[key]["pixels"] for e in self._episodes)
            mean = pixel_sum / pixels
            var = np.maximum(pixel_sumsq / pixels - mean**2, 0.0)
            stats[key] = {
                "min": _channel_list(np.min([e.image_stats[key]["min"] for e in self._episodes], axis=0)),
                "max": _channel_list(np.max([e.image_stats[key]["max"] for e in self._episodes], axis=0)),
                "mean": _channel_list(mean),
                "std": _channel_list(np.sqrt(var)),
                "count": [int(pixels)],
            }
        return stats

    # ------------------------------------------------------------- 파일 쓰기
    def _write_tasks(self) -> None:
        table = pa.table(
            {"task_index": pa.array(np.arange(len(self._tasks), dtype=np.int64)), "__index_level_0__": pa.array(self._tasks)},
        )
        table = table.replace_schema_metadata({"pandas": _PANDAS_META_TASKS})
        pq.write_table(table, self.root / "meta" / "tasks.parquet")

    def _write_data(self) -> None:
        columns = {
            "action": pa.array([row.tolist() for row in np.concatenate([e.action for e in self._episodes])], type=pa.list_(pa.float32())),
            "observation.state": pa.array(
                [row.tolist() for row in np.concatenate([e.state for e in self._episodes])], type=pa.list_(pa.float32())
            ),
        }
        timestamps = np.concatenate([e.timestamps for e in self._episodes]).astype(np.float32)
        frame_index = np.concatenate([e.frame_index for e in self._episodes])
        episode_index = np.concatenate([np.full(e.length, e.episode_index, dtype=np.int64) for e in self._episodes])
        index = np.arange(len(timestamps), dtype=np.int64)
        columns["timestamp"] = pa.array(timestamps, type=pa.float32())
        columns["frame_index"] = pa.array(frame_index, type=pa.int64())
        columns["episode_index"] = pa.array(episode_index, type=pa.int64())
        columns["index"] = pa.array(index, type=pa.int64())
        columns["task_index"] = pa.array(np.zeros(len(timestamps), dtype=np.int64), type=pa.int64())
        table = pa.table(columns)
        table = table.replace_schema_metadata(
            {
                "pandas": _pandas_metadata(
                    [
                        ("action", "list[float32]"),
                        ("observation.state", "list[float32]"),
                        ("timestamp", "float32"),
                        ("frame_index", "int64"),
                        ("episode_index", "int64"),
                        ("index", "int64"),
                        ("task_index", "int64"),
                    ]
                )
            }
        )
        pq.write_table(table, self.root / "data" / "chunk-000" / "file-000.parquet")

    def _write_episodes(self) -> None:
        rows = {}
        rows["episode_index"] = [e.episode_index for e in self._episodes]
        rows["data/chunk_index"] = [0 for _ in self._episodes]
        rows["data/file_index"] = [0 for _ in self._episodes]
        rows["dataset_from_index"] = [e.from_index for e in self._episodes]
        rows["dataset_to_index"] = [e.to_index for e in self._episodes]
        cumulative = 0
        for camera in self.cameras:
            key = f"videos/observation.images.{camera}"
            rows[f"{key}/chunk_index"] = [0 for _ in self._episodes]
            rows[f"{key}/file_index"] = [0 for _ in self._episodes]
            rows[f"{key}/from_timestamp"] = [float(e.from_index) / self.fps for e in self._episodes]
            rows[f"{key}/to_timestamp"] = [float(e.to_index) / self.fps for e in self._episodes]
        rows["tasks"] = [[e.task] for e in self._episodes]
        rows["length"] = [e.length for e in self._episodes]

        def add_stats(name: str, values: list) -> None:
            rows[f"stats/{name}/min"] = [v[0] for v in values]
            rows[f"stats/{name}/max"] = [v[1] for v in values]
            rows[f"stats/{name}/mean"] = [v[2] for v in values]
            rows[f"stats/{name}/std"] = [v[3] for v in values]
            rows[f"stats/{name}/count"] = [v[4] for v in values]

        add_stats("action", [_vector_stats(e.action.astype(np.float64), axis=0, as_lists=True) for e in self._episodes])
        add_stats("observation.state", [_vector_stats(e.state.astype(np.float64), axis=0, as_lists=True) for e in self._episodes])
        for camera in self.cameras:
            key = f"observation.images.{camera}"
            values = []
            for e in self._episodes:
                item = e.image_stats[key]
                mean = item["sum"] / item["pixels"]
                var = np.maximum(item["sumsq"] / item["pixels"] - mean**2, 0.0)
                values.append(
                    (
                        _channel_list(item["min"]),
                        _channel_list(item["max"]),
                        _channel_list(mean),
                        _channel_list(np.sqrt(var)),
                        [int(item["pixels"])],
                    )
                )
            add_stats(key, values)
        add_stats(
            "timestamp",
            [_vector_stats(e.timestamps.astype(np.float64).reshape(-1, 1), axis=0, as_lists=True) for e in self._episodes],
        )
        add_stats(
            "frame_index",
            [_vector_stats(e.frame_index.astype(np.float64).reshape(-1, 1), axis=0, as_lists=True) for e in self._episodes],
        )
        add_stats(
            "episode_index",
            [
                _vector_stats(np.full((e.length, 1), e.episode_index, dtype=np.float64), axis=0, as_lists=True)
                for e in self._episodes
            ],
        )
        add_stats(
            "index",
            [
                _vector_stats(np.arange(e.from_index, e.to_index, dtype=np.float64).reshape(-1, 1), axis=0, as_lists=True)
                for e in self._episodes
            ],
        )
        add_stats(
            "task_index",
            [_vector_stats(np.zeros((e.length, 1), dtype=np.float64), axis=0, as_lists=True) for e in self._episodes],
        )
        rows["meta/episodes/chunk_index"] = [0 for _ in self._episodes]
        rows["meta/episodes/file_index"] = [0 for _ in self._episodes]

        arrays, fields = {}, {}
        for name, values in rows.items():
            arrays[name], fields[name] = _arrow_field(name, values)
        table = pa.table(arrays, schema=pa.schema([pa.field(name, dtype[1]) for name, dtype in fields.items()]))
        pq.write_table(table, self.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    def finalize(self) -> Path:
        """영상을 닫고 메타데이터를 기록한다."""
        if self._finalized:
            return self.root
        if self._frames:
            raise RuntimeError("저장하지 않은 에피소드가 남아 있다.")
        if not self._episodes:
            raise RuntimeError("기록된 에피소드가 없다.")
        self._close_writers()
        self._write_tasks()
        self._write_data()
        # 파일 크기를 info.json에 넣기 위해 parquet을 먼저 쓰고 info를 만든다.
        info = self.build_info()
        (self.root / "meta" / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")
        (self.root / "meta" / "stats.json").write_text(
            json.dumps(self.build_stats(), ensure_ascii=False, indent=4), encoding="utf-8"
        )
        self._write_episodes()
        info = self.build_info()
        (self.root / "meta" / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")
        self._finalized = True
        self._closed = True
        return self.root

    def close(self) -> None:
        self._close_writers()

    def __enter__(self) -> LeRobotDatasetWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _channel_list(values: np.ndarray) -> list:
    """채널별 값을 [[[v0]], [[v1]], [[v2]]] 모양으로 만든다(이미지 피처 통계 규격)."""
    return [[[float(v)]] for v in np.asarray(values, dtype=float).reshape(-1)]


def _vector_stats(array: np.ndarray, axis: int = 0, as_lists: bool = False):
    """(min, max, mean, std, count) 묶음을 만든다."""
    """(min, max, mean, std, count) 묶음을 만든다."""
    if array.size == 0:
        values = (np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.array([0]))
    else:
        values = (
            array.min(axis=0),
            array.max(axis=0),
            array.mean(axis=0),
            array.std(axis=0),
            np.array([array.shape[axis]], dtype=np.int64),
        )
    if not as_lists:
        return {k: np.asarray(v).astype(float).tolist() for k, v in zip(("min", "max", "mean", "std", "count"), values)}
    return tuple(np.asarray(v).astype(float).tolist() if i < 4 else [int(v[0])] for i, v in enumerate(values))


def _arrow_field(name: str, values: list) -> tuple:
    """컬럼 이름과 값 모양을 보고 arrow 배열과 필드를 만든다."""
    sample = values[0]
    if name in ("meta/episodes/chunk_index", "meta/episodes/file_index", "episode_index", "length",
                "data/chunk_index", "data/file_index", "dataset_from_index", "dataset_to_index") or name.endswith(
        ("/chunk_index", "/file_index")
    ):
        return pa.array(np.asarray(values, dtype=np.int64), type=pa.int64()), (name, pa.int64())
    if name.endswith(("/from_timestamp", "/to_timestamp")):
        return pa.array(np.asarray(values, dtype=np.float64), type=pa.float64()), (name, pa.float64())
    if name == "tasks":
        return pa.array(values, type=pa.list_(pa.string())), (name, pa.list_(pa.string()))
    if isinstance(sample, list) and sample and isinstance(sample[0], list) and isinstance(sample[0][0], list):
        shape = np.asarray(sample).shape
        dtype = pa.list_(pa.list_(pa.list_(pa.float64())))
        return pa.array([np.asarray(v).tolist() for v in values], type=dtype), (name, dtype)
    if name.endswith("/count"):
        return pa.array(values, type=pa.list_(pa.int64())), (name, pa.list_(pa.int64()))
    dtype = pa.list_(pa.float64())
    return pa.array(values, type=dtype), (name, dtype)


# ------------------------------------------------------------------ 검수 도구


def inspect_dataset(root: str | Path, check_video_frames: bool = True, expect_cameras: int = 2) -> dict:
    """기록된 데이터셋을 읽어 규격과 앞뒤가 맞는지 확인한다.

    돌려주는 값은 `{"ok": bool, "...": 값, "problems": [...]}` 형태다.
    """
    _require_parquet()
    root = Path(root)
    problems: list[str] = []
    report: dict = {"root": str(root), "problems": problems}

    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        problems.append("meta/info.json이 없다")
        report["ok"] = False
        return report
    info = json.loads(info_path.read_text(encoding="utf-8"))
    report["info"] = info

    for key in ("action", "observation.state"):
        shape = info["features"].get(key, {}).get("shape")
        if shape != [6]:
            problems.append(f"{key} shape가 {shape}이다(기대값 [6])")

    cameras = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    report["cameras"] = cameras
    if len(cameras) != expect_cameras:
        problems.append(f"카메라 피처가 {len(cameras)}개다(기대값 {expect_cameras}개)")

    data_path = root / info["data_path"].format(chunk_index=0, file_index=0)
    if not data_path.exists():
        problems.append(f"데이터 파일이 없다: {data_path}")
        report["ok"] = False
        return report
    table = pq.read_table(data_path)
    report["data_rows"] = table.num_rows
    if table.num_rows != info["total_frames"]:
        problems.append(f"total_frames({info['total_frames']})와 parquet 행 수({table.num_rows})가 다르다")
    for column in ("action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        if column not in table.column_names:
            problems.append(f"데이터 parquet에 {column} 컬럼이 없다")

    episodes_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    if not episodes_path.exists():
        problems.append("meta/episodes/chunk-000/file-000.parquet이 없다")
        report["ok"] = False
        return report
    episodes = pq.read_table(episodes_path).to_pylist()
    report["episodes"] = len(episodes)
    if len(episodes) != info["total_episodes"]:
        problems.append(f"total_episodes({info['total_episodes']})와 에피소드 행 수({len(episodes)})가 다르다")
    lengths = [row["length"] for row in episodes]
    report["episode_lengths"] = lengths
    if sum(lengths) != info["total_frames"]:
        problems.append(f"에피소드 길이 합({sum(lengths)})과 total_frames({info['total_frames']})가 다르다")
    if [row["episode_index"] for row in episodes] != list(range(len(episodes))):
        problems.append("episode_index가 0부터 연속이 아니다")

    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    episode_index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    expected = np.concatenate([np.arange(n) / info["fps"] for n in lengths])
    if timestamps.shape == expected.shape and not np.allclose(timestamps, expected, atol=1e-5):
        problems.append("timestamp가 에피소드 안에서 0부터 fps 간격으로 증가하지 않는다")
    if episode_index.shape[0] and episode_index.max() >= len(episodes):
        problems.append("episode_index가 에피소드 수를 넘는다")
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    if action.ndim != 2 or action.shape[1] != 6:
        problems.append(f"action 모양이 {action.shape}이다")
    if state.ndim != 2 or state.shape[1] != 6:
        problems.append(f"observation.state 모양이 {state.shape}이다")

    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    if not stats:
        problems.append("meta/stats.json이 비어 있다")
    for key in ("action", "observation.state"):
        if key in stats:
            mean = np.asarray(stats[key]["mean"], dtype=np.float64)
            actual = np.asarray(table[key].to_pylist(), dtype=np.float64).mean(axis=0)
            if not np.allclose(mean, actual, atol=1e-4):
                problems.append(f"stats[{key}].mean이 실제 평균과 다르다")

    tasks_path = root / "meta" / "tasks.parquet"
    if tasks_path.exists():
        tasks = pq.read_table(tasks_path).to_pylist()
        report["tasks"] = [row.get("__index_level_0__") or row.get("task") for row in tasks]
    else:
        problems.append("meta/tasks.parquet이 없다")

    videos = {}
    for camera in cameras:
        path = root / "videos" / camera / "chunk-000" / "file-000.mp4"
        if not path.exists():
            problems.append(f"영상이 없다: {path}")
            continue
        entry = {"path": str(path), "size_mb": round(path.stat().st_size / 1e6, 3)}
        if check_video_frames:
            count = count_video_frames(path)
            entry["frames"] = count
            if count != info["total_frames"]:
                problems.append(f"{camera} 영상 프레임 수({count})와 total_frames({info['total_frames']})가 다르다")
        videos[camera] = entry
    report["videos"] = videos

    report["ok"] = not problems
    return report


def count_video_frames(path: str | Path) -> int:
    """영상 파일의 프레임 수를 센다."""
    if imageio is None:
        raise RuntimeError("영상 검사에는 imageio가 필요하다.")
    reader = imageio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        count = 0
        for _ in reader:
            count += 1
        if isinstance(meta, dict) and meta.get("nframes") not in (None, float("inf")) and int(meta["nframes"]) == count:
            return count
        return count
    finally:
        reader.close()


def read_episode(root: str | Path, episode_index: int = 0) -> dict:
    """테스트용으로 에피소드 하나를 표 형태로 읽는다(영상은 첫 프레임만)."""
    _require_parquet()
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    table = pq.read_table(root / info["data_path"].format(chunk_index=0, file_index=0))
    mask = np.asarray(table["episode_index"].to_pylist()) == episode_index
    data = {
        "action": np.asarray(table["action"].to_pylist(), dtype=np.float32)[mask],
        "observation.state": np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)[mask],
        "timestamp": np.asarray(table["timestamp"].to_pylist(), dtype=np.float32)[mask],
        "frame_index": np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)[mask],
    }
    images = {}
    if imageio is not None:
        for key, feature in info["features"].items():
            if feature.get("dtype") != "video":
                continue
            path = root / info["video_path"].format(video_key=key, chunk_index=0, file_index=0)
            if not path.exists():
                continue
            reader = imageio.get_reader(str(path))
            try:
                images[key] = [np.asarray(reader.get_data(i)) for i in data["frame_index"]]
            finally:
                reader.close()
    data["images"] = images
    return data
