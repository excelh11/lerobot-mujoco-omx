"""행동 복제(Behavior Cloning) 정책: 관측에서 액션 청크(action chunk)를 예측한다.

시연 데이터셋(`data/omx_cube_pick_place_*`)을 그대로 읽어, 관측에서 다음 몇 스텝의
관절 목표각을 한꺼번에 내는 정책을 `scikit-learn`의 `MLPRegressor` 앙상블로 학습한다.
학습된 정책은 가중치와 정규화 통계, 트레이 기준 위치를 한 파일(`.npz`)에 담아 두므로
평가 스크립트가 `scikit-learn` 없이도(넘파이만으로) 같은 예측을 다시 만들 수 있다.

관측 묶음
    관절 6축 상태(joint1~joint5, gripper)와 진행 단계(phase), 그리고 `global` 카메라
    RGB에서 색 분할로 뽑은 시각 특징을 이어 붙인 16차원 벡터다.

    index  이름               내용
    0~5    joint1 ~ gripper   관절각(rad)
    6      phase              에피소드 진행 비율(0~1)
    7~11   cube u, v, size, w, h   파란 큐브 덩어리의 무게중심·크기·외곽 크기(픽셀 정규화)
    12~13  cube - tray (u, v)      큐브와 초록 트레이의 화면상 거리
    14     distance              위 거리의 크기
    15     size ratio            큐브와 트레이의 겉보기 크기 비

행동
    다음 `horizon` 스텝의 관절 목표각 6차원을 이어 붙인 벡터. 정책은 이를
    `(horizon, 6)` 모양으로 돌려주고, 실행기는 앞에서부터 `exec_steps`개를 그대로 따라간다.
    한 청크를 여러 스텝 동안 열린 루프로 실행하고 다시 예측하는 방식(액션 청킹)이라,
    매 스텝 다시 예측할 때 생기는 오차 누적을 막는다.

    from il_mujoco.bc_policy import ActionChunkPolicy, build_observation, load_training_set

    dataset = load_training_set("data/omx_cube_pick_place_random_50", horizon=10)
    policy = train_action_chunk_policy(dataset["X"], dataset["Y"], horizon=10)
    policy.save("models/bc_policy.npz")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

#: 파란 큐브와 초록 트레이를 찾는 HSV 범위(OpenCV 기준 H 0~179, S·V 0~255)
BLUE_HSV_LOW = (100, 120, 60)
BLUE_HSV_HIGH = (130, 255, 255)
GREEN_HSV_LOW = (40, 80, 40)
GREEN_HSV_HIGH = (85, 255, 255)

#: 이보다 픽셀이 적으면 '보이지 않는다'로 보고 0벡터를 돌려준다.
MIN_BLOB_PIXELS = 12

STATE_DIM = 6
VISUAL_DIM = 9
OBSERVATION_DIM = STATE_DIM + 1 + VISUAL_DIM

OBSERVATION_NAMES = (
    "joint1", "joint2", "joint3", "joint4", "joint5", "gripper",
    "phase",
    "cube.u", "cube.v", "cube.size", "cube.w", "cube.h",
    "cube_tray.u", "cube_tray.v", "cube_tray.dist", "cube_tray.size_ratio",
)


# --------------------------------------------------------------------- 시각 특징


def color_blob(rgb: np.ndarray, low: tuple[int, int, int], high: tuple[int, int, int]) -> np.ndarray:
    """RGB 영상에서 색 덩어리의 무게중심·크기·외곽 크기를 뽑는다.

    돌려주는 값은 `(u, v, sqrt(면적 비), 외곽 너비, 외곽 높이)`이고, u와 v는 영상 크기로
    나눈 0~1 값, 크기는 영상 전체 픽셀 수로 나눈 값의 제곱근이다. 덩어리가 작으면
    (보이지 않으면) 0으로 채운 벡터를 돌려주므로 정책 입력 차원이 흔들리지 않는다.
    """
    rgb = np.asarray(rgb)
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
    ys, xs = np.nonzero(mask)
    if xs.size < MIN_BLOB_PIXELS:
        return np.zeros(5, dtype=np.float32)
    return np.array(
        [
            xs.mean() / width,
            ys.mean() / height,
            np.sqrt(xs.size / float(width * height)),
            (xs.max() - xs.min()) / width,
            (ys.max() - ys.min()) / height,
        ],
        dtype=np.float32,
    )


def measure_tray(rgb: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """초록 트레이의 화면 위치를 잰다. 보이지 않으면 `fallback`(없으면 0)을 쓴다."""
    blob = color_blob(rgb, GREEN_HSV_LOW, GREEN_HSV_HIGH)
    if blob[2] > 0.0:
        return blob
    if fallback is None:
        return np.zeros(5, dtype=np.float32)
    return np.asarray(fallback, dtype=np.float32)


def extract_visual_features(rgb: np.ndarray, tray_reference: np.ndarray) -> np.ndarray:
    """`global` 카메라 한 장에서 정책이 쓰는 시각 특징 9개를 만든다."""
    cube = color_blob(rgb, BLUE_HSV_LOW, BLUE_HSV_HIGH)
    tray = np.asarray(tray_reference, dtype=np.float32)
    delta = cube[:2] - tray[:2]
    distance = float(np.linalg.norm(delta))
    ratio = float(cube[2] / max(float(tray[2]), 1e-3))
    return np.concatenate([cube, delta, np.array([distance, ratio], dtype=np.float32)]).astype(np.float32)


def build_observation(
    state: np.ndarray,
    rgb: np.ndarray,
    tray_reference: np.ndarray,
    phase: float,
) -> np.ndarray:
    """관절 상태·진행 단계·시각 특징을 정책 입력 한 벡터로 묶는다."""
    state = np.asarray(state, dtype=np.float32).reshape(-1)
    if state.size != STATE_DIM:
        raise ValueError(f"관절 상태 차원이 {state.size}이다(기대값 {STATE_DIM}).")
    return np.concatenate([state, np.array([float(phase)], dtype=np.float32), extract_visual_features(rgb, tray_reference)])


# ------------------------------------------------------------------ 정책 클래스


def _relu_forward(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    """저장된 가중치로 MLP 순전파를 한다(활성화는 relu, 마지막 층은 선형)."""
    hidden = x
    for weight, bias in layers[:-1]:
        hidden = np.maximum(hidden @ weight + bias, 0.0)
    weight, bias = layers[-1]
    return hidden @ weight + bias


@dataclass
class ActionChunkPolicy:
    """액션 청크를 내는 행동 복제 정책(MLP 앙상블)."""

    horizon: int
    exec_steps: int
    members: list[list[tuple[np.ndarray, np.ndarray]]]
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    tray_reference: np.ndarray
    nominal_length: float = 100.0
    control_hz: float = 10.0
    metadata: dict = field(default_factory=dict)

    # -------------------------------------------------------------- 예측
    @property
    def action_dim(self) -> int:
        return int(self.members[0][-1][0].shape[1] // self.horizon) if self.members else STATE_DIM

    def predict(self, observation: np.ndarray) -> np.ndarray:
        """관측 하나로 `(horizon, 6)` 모양의 액션 청크를 예측한다."""
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        if observation.size != self.x_mean.size:
            raise ValueError(f"관측 차원이 {observation.size}이다(기대값 {self.x_mean.size}).")
        normalized = (observation - self.x_mean) / self.x_scale
        outputs = np.stack([_relu_forward(member, normalized) for member in self.members])
        chunk = outputs.mean(axis=0) * self.y_scale + self.y_mean
        return chunk.reshape(self.horizon, -1).astype(np.float32)

    def predict_from_frame(self, state: np.ndarray, rgb: np.ndarray, phase: float) -> np.ndarray:
        """관절 상태와 카메라 한 장으로 바로 액션 청크를 예측한다."""
        return self.predict(build_observation(state, rgb, self.tray_reference, phase))

    def phase_at(self, step: int) -> float:
        """스텝 번호를 정책이 학습한 진행 비율로 바꾼다."""
        return float(min(max(step / max(self.nominal_length - 1.0, 1.0), 0.0), 1.0))

    # -------------------------------------------------------------- 저장
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "x_mean": self.x_mean,
            "x_scale": self.x_scale,
            "y_mean": self.y_mean,
            "y_scale": self.y_scale,
            "tray_reference": self.tray_reference,
        }
        for index, member in enumerate(self.members):
            for layer, (weight, bias) in enumerate(member):
                arrays[f"member{index}_w{layer}"] = weight
                arrays[f"member{index}_b{layer}"] = bias
        meta = {
            "horizon": int(self.horizon),
            "exec_steps": int(self.exec_steps),
            "members": len(self.members),
            "layers": len(self.members[0]) if self.members else 0,
            "observation_names": list(OBSERVATION_NAMES),
            "nominal_length": float(self.nominal_length),
            "control_hz": float(self.control_hz),
            **self.metadata,
        }
        arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ActionChunkPolicy":
        with np.load(Path(path)) as data:
            meta = json.loads(str(data["meta"]))
            members = []
            for index in range(int(meta["members"])):
                layers = []
                for layer in range(int(meta["layers"])):
                    layers.append((data[f"member{index}_w{layer}"], data[f"member{index}_b{layer}"]))
                members.append(layers)
            return cls(
                horizon=int(meta["horizon"]),
                exec_steps=int(meta["exec_steps"]),
                members=members,
                x_mean=data["x_mean"],
                x_scale=data["x_scale"],
                y_mean=data["y_mean"],
                y_scale=data["y_scale"],
                tray_reference=data["tray_reference"],
                nominal_length=float(meta.get("nominal_length", 100.0)),
                control_hz=float(meta.get("control_hz", 10.0)),
                metadata={k: v for k, v in meta.items() if k not in ("horizon", "exec_steps", "members", "layers")},
            )

    def describe(self) -> dict:
        """정책 파일의 요약(README·보고에 그대로 쓸 수 있는 값)."""
        hidden = [int(weight.shape[1]) for weight, _ in self.members[0][:-1]] if self.members else []
        params = sum(int(w.size + b.size) for member in self.members for w, b in member)
        return {
            "horizon": self.horizon,
            "exec_steps": self.exec_steps,
            "ensemble": len(self.members),
            "input_dim": int(self.x_mean.size),
            "hidden": hidden,
            "parameters": params,
            "nominal_length": round(self.nominal_length, 3),
            "tray_reference": [round(float(v), 4) for v in self.tray_reference],
            **self.metadata,
        }


# ------------------------------------------------------------------- 학습


def train_action_chunk_policy(
    X: np.ndarray,
    Y: np.ndarray,
    horizon: int,
    *,
    exec_steps: int = 5,
    ensemble: int = 5,
    hidden: tuple[int, int] = (256, 256),
    epochs: int = 400,
    seed: int = 0,
    tray_reference: np.ndarray | None = None,
    nominal_length: float = 100.0,
    control_hz: float = 10.0,
    metadata: dict | None = None,
    verbose: bool = True,
) -> ActionChunkPolicy:
    """관측·액션 청크 표본으로 정책 앙상블을 학습한다.

    입력과 출력을 표준화한 뒤 `MLPRegressor`를 서로 다른 시드로 여러 개 학습하고,
    추론할 때 그 평균을 쓴다. 앙상블 평균이 한 모델의 흔들림을 눌러 주어
    폐루프 실행이 눈에 띄게 안정해진다.
    """
    from sklearn.neural_network import MLPRegressor

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X와 Y는 2차원 배열이어야 한다.")
    if Y.shape[1] != horizon * STATE_DIM:
        raise ValueError(f"Y의 열 수가 {Y.shape[1]}이다(기대값 {horizon * STATE_DIM}).")

    x_mean = X.mean(axis=0).astype(np.float64)
    # 값이 거의 변하지 않는 특징은 표준편차가 0에 가까워지므로 하한을 둔다.
    x_scale = np.maximum(X.std(axis=0).astype(np.float64), 1e-2)
    y_mean = Y.mean(axis=0).astype(np.float64)
    y_scale = np.maximum(Y.std(axis=0).astype(np.float64), 1e-6)
    Z = (X - x_mean) / x_scale
    T = (Y - y_mean) / y_scale

    members: list[list[tuple[np.ndarray, np.ndarray]]] = []
    scores: list[float] = []
    iterations: list[int] = []
    for index in range(ensemble):
        model = MLPRegressor(
            hidden_layer_sizes=tuple(hidden),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=int(epochs),
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            tol=1e-5,
            random_state=int(seed) + index,
        )
        model.fit(Z, T)
        members.append([(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in zip(model.coefs_, model.intercepts_)])
        if getattr(model, "validation_scores_", None):
            scores.append(float(model.validation_scores_[-1]))
        iterations.append(int(model.n_iter_))
        if verbose:
            print(f"  학습 {index + 1}/{ensemble}: {model.n_iter_}회 반복, 검증 R² {scores[-1] if scores else float('nan'):.4f}")

    tray = np.zeros(5, dtype=np.float32) if tray_reference is None else np.asarray(tray_reference, dtype=np.float32)
    policy = ActionChunkPolicy(
        horizon=int(horizon),
        exec_steps=int(exec_steps),
        members=members,
        x_mean=x_mean,
        x_scale=x_scale,
        y_mean=y_mean,
        y_scale=y_scale,
        tray_reference=tray,
        nominal_length=float(nominal_length),
        control_hz=float(control_hz),
        metadata={"validation_r2": [round(v, 4) for v in scores], "iterations": iterations, **(metadata or {})},
    )
    return policy


def action_error(policy: ActionChunkPolicy, X: np.ndarray, Y: np.ndarray, horizon: int, limit: int | None = None) -> dict:
    """표본에 대한 한 스텝 앞 행동 오차(rad)를 잰다. 학습이 얼마나 맞았는지 보는 값이다."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if limit is not None:
        X = X[:limit]
        Y = Y[:limit]
    predictions = np.stack([policy.predict(row)[0] for row in X])
    truth = Y[:, :STATE_DIM]
    error = np.abs(predictions - truth)
    return {
        "samples": int(len(X)),
        "mean_abs": [round(float(v), 5) for v in error.mean(axis=0)],
        "max_abs": [round(float(v), 5) for v in error.max(axis=0)],
        "overall_mean_abs": round(float(error.mean()), 5),
    }


# --------------------------------------------------------- 데이터셋 → 학습 표본


def _read_video_blobs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """영상 한 편을 한 번만 디코딩하며 큐브·트레이 색 덩어리를 프레임마다 잰다."""
    capture = cv2.VideoCapture(str(path))
    cube_rows: list[np.ndarray] = []
    tray_rows: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cube_rows.append(color_blob(rgb, BLUE_HSV_LOW, BLUE_HSV_HIGH))
            tray_rows.append(color_blob(rgb, GREEN_HSV_LOW, GREEN_HSV_HIGH))
    finally:
        capture.release()
    if not cube_rows:
        raise RuntimeError(f"영상을 읽지 못했다: {path}")
    return np.stack(cube_rows), np.stack(tray_rows)


def load_training_set(
    root: str | Path,
    horizon: int = 10,
    camera: str = "global",
    verbose: bool = True,
) -> dict:
    """LeRobotDataset v3.0 폴더에서 정책 학습 표본을 만든다.

    `data/*.parquet`의 `observation.state`·`action`과 `videos/.../*.mp4`를 함께 읽어,
    프레임마다 관측 벡터와 다음 `horizon` 스텝의 액션 청크를 짝지어 돌려준다.
    에피소드 끝에서는 남은 칸을 마지막 행동으로 채워 청크 길이를 맞춘다.
    """
    import pyarrow.parquet as pq

    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"데이터셋 메타데이터가 없다: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    data_path = root / info["data_path"].format(chunk_index=0, file_index=0)
    table = pq.read_table(data_path)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    episode_index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)

    video_path = root / info["video_path"].format(video_key=f"observation.images.{camera}", chunk_index=0, file_index=0)
    if not video_path.exists():
        raise FileNotFoundError(f"카메라 영상이 없다: {video_path}")
    cube_blobs, tray_blobs = _read_video_blobs(video_path)
    if len(cube_blobs) != len(states):
        raise ValueError(f"영상 프레임 수({len(cube_blobs)})와 표 행 수({len(states)})가 다르다.")

    # 트레이 기준 위치는 데이터셋 전체에서 잡은 중앙값을 쓴다(가끔 팔에 가려지므로 중앙값이 안전하다).
    visible = tray_blobs[:, 2] > 0
    tray_reference = np.median(tray_blobs[visible], axis=0).astype(np.float32) if visible.any() else np.zeros(5, dtype=np.float32)

    X_rows: list[np.ndarray] = []
    Y_rows: list[np.ndarray] = []
    lengths: list[int] = []
    for episode in range(int(info["total_episodes"])):
        mask = episode_index == episode
        episode_states = states[mask]
        episode_actions = actions[mask]
        episode_cube = cube_blobs[mask]
        length = len(episode_actions)
        lengths.append(length)
        delta = episode_cube[:, :2] - tray_reference[:2]
        distance = np.linalg.norm(delta, axis=1)
        ratio = episode_cube[:, 2] / max(float(tray_reference[2]), 1e-3)
        visual = np.concatenate([episode_cube, delta, np.stack([distance, ratio], axis=1)], axis=1).astype(np.float32)
        phases = (np.arange(length, dtype=np.float32) / max(length - 1, 1)).reshape(-1, 1)
        X_rows.append(np.concatenate([episode_states, phases, visual], axis=1).astype(np.float32))
        chunks = np.full((length, horizon, STATE_DIM), episode_actions[-1], dtype=np.float32)
        for offset in range(horizon):
            end = min(length, length - offset)
            chunks[:end, offset] = episode_actions[offset:offset + end]
        Y_rows.append(chunks.reshape(length, -1))

    X = np.concatenate(X_rows, axis=0)
    Y = np.concatenate(Y_rows, axis=0)
    if verbose:
        print(
            f"  데이터 로드: {root.name} · 에피소드 {len(lengths)}개 · 프레임 {len(X)}개 · "
            f"에피소드 길이 {min(lengths)}~{max(lengths)}"
        )
    return {
        "X": X,
        "Y": Y,
        "tray_reference": tray_reference,
        "nominal_length": float(np.mean(lengths)),
        "episode_lengths": lengths,
        "fps": float(info.get("fps", 10.0)),
        "root": str(root),
        "observation_dim": int(X.shape[1]),
    }


# ------------------------------------------------------------------- 실행/평가


def run_episode(
    env,
    policy: ActionChunkPolicy,
    cube_xy: tuple[float, float] | None = None,
    cube_yaw: float | None = None,
    max_steps: int = 200,
    settle_steps: int = 150,
    capture: bool = False,
) -> dict:
    """정책으로 환경에서 한 에피소드를 돌린다.

    `exec_steps`마다 한 번 예측하고 그 청크의 앞부분을 차례로 실행한다. 성공하면
    바로 끝내고, 끝까지 성공하지 못하면 마지막 판정 값을 그대로 돌려준다.
    `capture=True`면 파지 순간·적재 순간·마지막 장면을 함께 담는다.
    """
    env.reset(cube_xy=cube_xy, cube_yaw=cube_yaw, settle_steps=settle_steps)
    observation = env.observation()
    chunk: np.ndarray | None = None
    info = env.evaluate_success()
    frames: dict[str, np.ndarray] = {}
    step = -1
    for step in range(max_steps):
        if chunk is None or step % policy.exec_steps == 0:
            phase = policy.phase_at(step)
            observation_vector = build_observation(
                observation["observation.state"],
                observation["observation.images.global"],
                policy.tray_reference,
                phase,
            )
            chunk = policy.predict(observation_vector)
        action = chunk[step % policy.exec_steps]
        env.set_joint_targets(action)
        env.physics_step()
        observation = env.observation()
        info = env.evaluate_success()
        if capture:
            # 그리퍼 벌어짐은 완전히 닫혀도 24mm다. 큐브를 물면 30mm 근처에서 멈춘다.
            if "grasp" not in frames and info["gripper_opening"] < 0.032:
                frames["grasp"] = np.array(observation["observation.images.global"], copy=True)
                frames["grasp_wrist"] = np.array(observation["observation.images.wrist"], copy=True)
            if "place" not in frames and info["inside"]:
                frames["place"] = np.array(observation["observation.images.global"], copy=True)
        if info["success"]:
            break
    if capture:
        frames["final"] = np.array(observation["observation.images.global"], copy=True)
    return {
        "success": bool(info["success"]),
        "steps": int(step + 1),
        "inside": bool(info["inside"]),
        "resting": bool(info["resting"]),
        "released": bool(info["released"]),
        "cube_pos": [round(float(v), 4) for v in info["cube_pos"]],
        "cube_xy_error_mm": round(float(info["metrics"]["cube_xy_error"]) * 1000.0, 2),
        "tcp_cube_distance_mm": round(float(info["metrics"]["tcp_cube_distance"]) * 1000.0, 2),
        "cube_xy": None if cube_xy is None else [round(float(cube_xy[0]), 4), round(float(cube_xy[1]), 4)],
        "cube_yaw_deg": None if cube_yaw is None else round(float(np.degrees(cube_yaw)), 2),
        "frames": frames,
    }


def evaluate_policy(
    env,
    policy: ActionChunkPolicy,
    fixed_cases: int = 5,
    random_cases: int = 20,
    fixed_xy: tuple[float, float] = (0.210, 0.000),
    seed: int = 0,
    max_steps: int = 200,
    capture_success: bool = True,
    progress: bool = True,
) -> dict:
    """고정 배치와 무작위 배치에서 정책을 돌려 성공 횟수를 센다."""
    cases: list[tuple[tuple[float, float], float, str]] = [
        (fixed_xy, 0.0, "fixed") for _ in range(int(fixed_cases))
    ]
    rng = np.random.default_rng(seed)
    for _ in range(int(random_cases)):
        xy, yaw = env.sample_cube_pose(rng)
        cases.append((xy, yaw, "random"))

    results: list[dict] = []
    frames: dict[str, np.ndarray] = {}
    for index, (xy, yaw, kind) in enumerate(cases):
        record = run_episode(env, policy, cube_xy=xy, cube_yaw=yaw, max_steps=max_steps, capture=capture_success)
        if capture_success and not frames and record["success"]:
            frames = {k: v for k, v in record["frames"].items() if isinstance(v, np.ndarray)}
            record.pop("frames", None)
        else:
            record.pop("frames", None)
        record["kind"] = kind
        record["index"] = index
        results.append(record)
        if progress:
            status = "성공" if record["success"] else "실패"
            print(
                f"  [{index + 1:2d}/{len(cases)}] {kind:6s} 큐브 ({xy[0]:.3f}, {xy[1]:.3f}) "
                f"yaw {np.degrees(yaw):6.1f}도 · {status} · {record['steps']:3d}스텝 · "
                f"트레이 오차 {record['cube_xy_error_mm']:.1f}mm"
            )

    def summarize(rows: list[dict]) -> dict:
        if not rows:
            return {"episodes": 0, "success": 0, "rate": 0.0}
        successes = [row for row in rows if row["success"]]
        return {
            "episodes": len(rows),
            "success": len(successes),
            "rate": round(len(successes) / len(rows), 4),
            "mean_steps": round(float(np.mean([row["steps"] for row in rows])), 1),
            "mean_cube_xy_error_mm": round(float(np.mean([row["cube_xy_error_mm"] for row in rows])), 2),
            "mean_cube_xy_error_mm_success": (
                round(float(np.mean([row["cube_xy_error_mm"] for row in successes])), 2) if successes else None
            ),
            "max_cube_xy_error_mm_success": (
                round(float(np.max([row["cube_xy_error_mm"] for row in successes])), 2) if successes else None
            ),
        }

    overall = summarize(results)
    return {
        "overall": overall,
        "fixed": summarize([row for row in results if row["kind"] == "fixed"]),
        "random": summarize([row for row in results if row["kind"] == "random"]),
        "episodes": results,
        "frames": frames,
        "exec_steps": int(policy.exec_steps),
        "horizon": int(policy.horizon),
        "seed": int(seed),
    }
