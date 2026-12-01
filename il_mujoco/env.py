"""MuJoCo 모방학습 환경 래퍼.

한 스텝의 규격은 LeRobot 데이터셋과 같은 모양으로 맞춘다.

    관측(observation)  observation.images.global  (240, 320, 3) uint8
                        observation.images.wrist   (240, 320, 3) uint8
                        observation.state          (6,) float32  [joint1..joint5, gripper] rad
    행동(action)        (6,) float32  관절 목표각. 그대로 위치 서보의 ctrl로 들어간다.

제어 주기는 기본 10 Hz이고, 물리 스텝(0.002 s)을 50번 돌려 한 스텝을 만든다.
성공 판정은 사람이 보지 않고도 끝났는지 알 수 있도록 세 조건을 모두 만족해야 한다.

    안착   큐브 중심이 트레이 안쪽(±22mm)에 있다
    놓임   큐브 중심 높이가 트레이 바닥에 닿은 범위(12~28mm)이고 거의 멈춰 있다
    분리   손끝이 큐브에서 55mm 이상 떨어졌고 그리퍼가 열려 있다
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# 헤드리스 환경에서도 오프스크린 렌더링이 되도록 EGL을 기본으로 잡는다.
# 화면이 있는 환경(DISPLAY 설정)이나 사용자가 직접 지정한 경우는 건드리지 않는다.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

from .ik import ARM_JOINT_NAMES, PoseIK

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = PROJECT_ROOT / "models" / "scene_cube.xml"

# 큐브를 놓는 영역(로봇 베이스 원점 기준, m). 17~24cm 앞, 좌우 ±8cm 안쪽.
CUBE_X_RANGE = (0.170, 0.240)
CUBE_Y_RANGE = (-0.080, 0.050)
CUBE_YAW_RANGE = (-np.pi / 4.0, np.pi / 4.0)

# 트레이 규격과 성공 판정 문턱값
TRAY_INNER_HALF = 0.040
CUBE_HALF = 0.015
SUCCESS_XY_TOL = 0.022
SUCCESS_Z_MIN = 0.012
SUCCESS_Z_MAX = 0.028
SUCCESS_LINEAR_SPEED = 0.05
SUCCESS_RELEASE_DISTANCE = 0.055
SUCCESS_GRIPPER_OPEN = 0.020


@dataclass
class EnvConfig:
    """환경 설정."""

    model_path: Path | str = DEFAULT_SCENE
    image_size: tuple[int, int] = (240, 320)  # (height, width)
    cameras: tuple[str, ...] = ("global", "wrist")
    control_hz: float = 10.0
    max_steps: int = 200
    render: bool = True
    render_shadows: bool = True
    seed: int | None = None


@dataclass
class StepInfo:
    """한 스텝의 진단 정보."""

    success: bool
    inside: bool
    resting: bool
    released: bool
    cube_pos: np.ndarray
    tcp_pos: np.ndarray
    gripper_opening: float
    step: int
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "success": bool(self.success),
            "inside": bool(self.inside),
            "resting": bool(self.resting),
            "released": bool(self.released),
            "cube_pos": np.asarray(self.cube_pos, dtype=float).tolist(),
            "tcp_pos": np.asarray(self.tcp_pos, dtype=float).tolist(),
            "gripper_opening": float(self.gripper_opening),
            "step": int(self.step),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
        }


class PickPlaceEnv:
    """책상 위 큐브를 트레이에 옮기는 MuJoCo 환경."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        self.model = mujoco.MjModel.from_xml_path(str(self.config.model_path))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.config.seed)
        self._renderer: mujoco.Renderer | None = None
        self._step_count = 0

        self.joint_names = tuple(ARM_JOINT_NAMES)
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=int)
        self.dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=int)
        self.joint_low = np.array([self.model.jnt_range[j, 0] for j in self.joint_ids])
        self.joint_high = np.array([self.model.jnt_range[j, 1] for j in self.joint_ids])

        self.cube_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.tcp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.tray_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tray_center")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])
        self.cube_dof_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")])

        self.physics_steps_per_control = max(1, int(round(1.0 / (self.config.control_hz * self.model.opt.timestep))))
        self.ik = PoseIK(self.model)

        # 대기 자세: 큐브와 트레이를 가리지 않고, 손끝이 책상 위에 뜬 자세.
        self.home_q = np.array([0.00, 0.95, -1.55, -0.95, 0.00, 0.028], dtype=float)

    # ------------------------------------------------------------------ 기본
    @property
    def tray_center(self) -> np.ndarray:
        return self.data.site_xpos[self.tray_site].copy()

    @property
    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    @property
    def gripper_opening(self) -> float:
        """손가락 안쪽 면 사이 거리(m)."""
        return float(0.024 + 2.0 * self.data.qpos[self.qpos_adr[-1]])

    def joint_state(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].astype(np.float32)

    def current_q(self) -> np.ndarray:
        """현재 관절각(실수 배열). 계획 실행 중 측정값으로 쓴다."""
        return self.data.qpos[self.qpos_adr].astype(np.float64).copy()

    def joint_velocity(self) -> np.ndarray:
        return self.data.qvel[self.dof_adr].astype(np.float64)

    def set_joint_targets(self, action: np.ndarray) -> None:
        """위치 서보 목표각을 넣는다. 관절 한계를 넘는 값은 잘라 낸다."""
        ctrl = np.clip(np.asarray(action, dtype=float).reshape(-1), self.joint_low, self.joint_high)
        if ctrl.size != self.model.nu:
            raise ValueError(f"행동 차원이 맞지 않는다: {ctrl.size} (기대값 {self.model.nu})")
        self.data.ctrl[:] = ctrl

    def physics_step(self, n: int | None = None) -> None:
        for _ in range(n if n is not None else self.physics_steps_per_control):
            mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------- 큐브 배치
    def set_cube_pose(self, xy: tuple[float, float], yaw: float, z: float = CUBE_HALF + 0.001) -> None:
        """큐브의 위치와 방향을 직접 지정한다."""
        adr = self.cube_qpos_adr
        self.data.qpos[adr : adr + 3] = (float(xy[0]), float(xy[1]), float(z))
        self.data.qpos[adr + 3 : adr + 7] = (float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0)))
        self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def sample_cube_pose(self, rng: np.random.Generator | None = None) -> tuple[tuple[float, float], float]:
        """놓는 영역 안에서 큐브 위치와 방향을 뽑는다."""
        rng = rng or self.rng
        x = rng.uniform(*CUBE_X_RANGE)
        y = rng.uniform(*CUBE_Y_RANGE)
        yaw = rng.uniform(*CUBE_YAW_RANGE)
        return (float(x), float(y)), float(yaw)

    def reset(
        self,
        cube_xy: tuple[float, float] | None = None,
        cube_yaw: float | None = None,
        randomize: bool = True,
        settle_steps: int = 150,
    ) -> dict:
        """에피소드를 처음 상태로 되돌린다."""
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        self.data.qpos[self.qpos_adr] = self.home_q
        self.data.ctrl[:] = self.home_q
        if cube_xy is None:
            cube_xy, sampled_yaw = ((0.210, 0.000), 0.0) if not randomize else self.sample_cube_pose()
            if cube_yaw is None:
                cube_yaw = sampled_yaw
        self.set_cube_pose(cube_xy, 0.0 if cube_yaw is None else cube_yaw)
        mujoco.mj_forward(self.model, self.data)
        self.physics_step(settle_steps)
        return self.observation()

    # ------------------------------------------------------------- 관측/스텝
    def _render(self, camera: str) -> np.ndarray:
        height, width = self.config.image_size
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera)
        if not self.config.render_shadows:
            # 그림자 패스는 소프트웨어 렌더링에서 프레임당 비용이 크다. 대량 기록에서는 끈다.
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return self._renderer.render().copy()

    def observation(self, render: bool | None = None) -> dict:
        """정책이 받는 관측 묶음."""
        obs = {"observation.state": self.joint_state()}
        do_render = self.config.render if render is None else render
        if do_render:
            for camera in self.config.cameras:
                obs[f"observation.images.{camera}"] = self._render(camera)
        return obs

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        """행동을 적용하고 한 제어 주기만큼 진행한다."""
        self.set_joint_targets(action)
        self.physics_step()
        self._step_count += 1
        info = self.evaluate_success()
        obs = self.observation()
        reward = 1.0 if info["success"] else 0.0
        terminated = bool(info["success"])
        truncated = self._step_count >= self.config.max_steps
        return obs, reward, terminated, {"success": terminated, "truncated": truncated, **info}

    def hold(self, action: np.ndarray, steps: int, render: bool = False) -> None:
        """같은 목표각을 유지한 채 스텝을 진행한다(정착 대기)."""
        self.set_joint_targets(action)
        for _ in range(steps):
            self.physics_step()
            self._step_count += 1

    # ------------------------------------------------------------- 성공 판정
    def evaluate_success(self) -> dict:
        """자동 성공 판정. 세 조건과 각 조건의 값을 함께 돌려준다."""
        cube = self.cube_pos
        tray = self.tray_center
        tcp = self.tcp_pos
        speed = float(np.linalg.norm(self.data.qvel[self.cube_dof_adr : self.cube_dof_adr + 3]))
        inside = bool(abs(cube[0] - tray[0]) <= SUCCESS_XY_TOL and abs(cube[1] - tray[1]) <= SUCCESS_XY_TOL)
        resting = bool(SUCCESS_Z_MIN <= cube[2] <= SUCCESS_Z_MAX and speed <= SUCCESS_LINEAR_SPEED)
        distance = float(np.linalg.norm(tcp - cube))
        released = bool(distance >= SUCCESS_RELEASE_DISTANCE and self.gripper_opening >= SUCCESS_GRIPPER_OPEN)
        return {
            "success": bool(inside and resting and released),
            "inside": inside,
            "resting": resting,
            "released": released,
            "cube_pos": cube,
            "tcp_pos": tcp,
            "gripper_opening": self.gripper_opening,
            "step": self._step_count,
            "metrics": {
                "cube_xy_error": float(np.linalg.norm(cube[:2] - tray[:2])),
                "cube_speed": speed,
                "tcp_cube_distance": distance,
            },
        }

    def step_info(self) -> StepInfo:
        """`evaluate_success` 결과를 데이터클래스로 감싼다."""
        raw = self.evaluate_success()
        return StepInfo(
            success=raw["success"],
            inside=raw["inside"],
            resting=raw["resting"],
            released=raw["released"],
            cube_pos=raw["cube_pos"],
            tcp_pos=raw["tcp_pos"],
            gripper_opening=raw["gripper_opening"],
            step=raw["step"],
            metrics=raw["metrics"],
        )

    # ------------------------------------------------------------------ 기타
    def solve_ik(self, position, quat, q_init=None):
        return self.ik.solve(np.asarray(position, dtype=float), quat, q_init=q_init)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> PickPlaceEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
