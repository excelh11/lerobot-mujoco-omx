"""Jacobian 기반 Damped Least Squares(DLS) 역기구학.

관측한 손끝(site `tcp`)의 자세를 목표 자세로 옮기는 관절각을 반복적으로 구한다.
일반적인 야코비안 전치(J^T) 방식과 달리, 특이점 근처에서 관절각이 튀지 않도록
감쇠항(damping)을 더한 정규방정식을 푼다.

    Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e

여기서 J는 6×n 작업공간 야코비안(위치 3 + 회전 3), e는 6차원 자세 오차,
λ는 감쇠 계수다. 감쇠항 때문에 특이점에서도 Δq의 크기가 제한된다.

관절은 5개(회전 5축)이고 작업공간 목표는 6차원이므로, 이 팔은 6차원 자세를
모두 만족하는 자세를 항상 가질 수는 없다. 대신 이 과제에서 쓰는 목표 자세
(손끝이 아래를 향하고, 손가락이 큐브 면과 나란한 파지 자세)는 5축으로
정확히 도달 가능하도록 골랐다. 도달할 수 없는 목표를 주면 잔차가 남고,
`solve()`가 그 잔차를 그대로 돌려준다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

try:  # 부드러운 가감속 곡선을 만들 때만 쓴다.
    from scipy.interpolate import CubicHermiteSpline
except ImportError:  # pragma: no cover - 선택 의존성
    CubicHermiteSpline = None

# 데이터셋의 6차원 관절 순서와 같다.
ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper")


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """(w, x, y, z) 쿼터니언을 3×3 회전행렬로 바꾼다."""
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """3×3 회전행렬을 단위 (w, x, y, z) 쿼터니언으로 바꾼다."""
    m = np.asarray(mat, dtype=float)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quat = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    quat /= np.linalg.norm(quat)
    return quat if quat[0] >= 0 else -quat


def rotvec_from_mats(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """두 회전행렬 사이의 회전벡터(축-각, 크기=각도[rad])를 구한다."""
    rel = np.asarray(target, dtype=float) @ np.asarray(current, dtype=float).T
    cos_theta = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_theta))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # 180도 회전: 대각 성분에서 축을 복원한다.
        axis = np.sqrt(np.maximum(np.diag(rel) + 1.0, 0.0) / 2.0)
        axis /= max(np.linalg.norm(axis), 1e-9)
        return axis * angle
    return axis / norm * angle


def down_grasp_matrix(yaw: float) -> np.ndarray:
    """손끝이 연직 아래를 향하고, 손가락이 평면 위 yaw 방향과 나란한 회전행렬."""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[0.0, c, s], [0.0, s, -c], [-1.0, 0.0, 0.0]])


def down_grasp_quat(yaw: float) -> np.ndarray:
    """`down_grasp_matrix`의 쿼터니언."""
    return mat_to_quat(down_grasp_matrix(yaw))


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """축-각을 회전행렬로 바꾼다(Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


@dataclass
class IKResult:
    """역기구학 한 번의 결과."""

    q: np.ndarray
    pos_error: float
    rot_error: float
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "q": self.q.tolist(),
            "pos_error": float(self.pos_error),
            "rot_error": float(self.rot_error),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
        }


class PoseIK:
    """site 하나의 자세를 목표로 하는 DLS 역기구학 풀이기."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "tcp",
        joint_names: tuple[str, ...] = ARM_JOINT_NAMES,
        damping: float = 0.030,
        pos_weight: float = 1.0,
        rot_weight: float = 0.30,
        max_step: float = 0.25,
        pos_tol: float = 5e-4,
        rot_tol: float = 1.5e-2,
        max_iters: int = 200,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"site를 찾을 수 없다: {site_name}")
        self.joint_names = tuple(joint_names)
        self.joint_ids = []
        self.qpos_adr = []
        self.dof_adr = []
        for name in self.joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"관절을 찾을 수 없다: {name}")
            self.joint_ids.append(jid)
            self.qpos_adr.append(int(model.jnt_qposadr[jid]))
            self.dof_adr.append(int(model.jnt_dofadr[jid]))
        self.qpos_adr = np.array(self.qpos_adr)
        self.dof_adr = np.array(self.dof_adr)
        self.lower = np.array([model.jnt_range[j, 0] for j in self.joint_ids])
        self.upper = np.array([model.jnt_range[j, 1] for j in self.joint_ids])
        self.damping = float(damping)
        self.pos_weight = float(pos_weight)
        self.rot_weight = float(rot_weight)
        self.max_step = float(max_step)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.max_iters = int(max_iters)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ 상태
    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """관절각 q에 대한 손끝 위치와 회전행렬을 계산한다(다른 관절 값은 유지)."""
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.qpos_adr] = np.clip(q, self.lower, self.upper)
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def current_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def current_q(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    # ------------------------------------------------------------------ 풀이
    def _error(self, target_pos: np.ndarray, target_quat: np.ndarray | None) -> np.ndarray:
        pos = self.data.site_xpos[self.site_id]
        rot = self.data.site_xmat[self.site_id].reshape(3, 3)
        e_pos = (np.asarray(target_pos, dtype=float) - pos) * self.pos_weight
        if target_quat is None:
            e_rot = np.zeros(3)
        else:
            e_rot = rotvec_from_mats(rot, quat_to_mat(target_quat)) * self.rot_weight
        return np.concatenate([e_pos, e_rot])

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        max_iters: int | None = None,
    ) -> IKResult:
        """목표 자세에 대한 관절각을 반복 계산한다."""
        if q_init is not None:
            self.forward(np.asarray(q_init, dtype=float))
        q = self.current_q()
        iterations = int(max_iters or self.max_iters)
        history: list[float] = []
        e = self._error(target_pos, target_quat)
        for it in range(1, iterations + 1):
            pos_err = float(np.linalg.norm(e[:3])) / self.pos_weight
            rot_err = float(np.linalg.norm(e[3:])) / self.rot_weight
            history.append(pos_err)
            if pos_err <= self.pos_tol and rot_err <= self.rot_tol:
                return IKResult(q=q, pos_error=pos_err, rot_error=rot_err, iterations=it - 1, converged=True, history=history)
            if rot_err == 0.0:
                jac = self._jacp[:, self.dof_adr]
            else:
                mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
                jac = np.vstack([self._jacp[:, self.dof_adr] * self.pos_weight, self._jacr[:, self.dof_adr] * self.rot_weight])
            # DLS 정규방정식: (J Jᵀ + λ² I) y = e,  Δq = Jᵀ y
            a = jac @ jac.T + (self.damping**2) * np.eye(6)
            y = np.linalg.solve(a, e)
            dq = jac.T @ y
            norm = float(np.linalg.norm(dq))
            if norm > self.max_step:
                dq *= self.max_step / norm
            q = np.clip(q + dq, self.lower, self.upper)
            self.data.qpos[self.qpos_adr] = q
            mujoco.mj_forward(self.model, self.data)
            e = self._error(target_pos, target_quat)
        pos_err = float(np.linalg.norm(e[:3])) / self.pos_weight
        rot_err = float(np.linalg.norm(e[3:])) / self.rot_weight
        return IKResult(
            q=q,
            pos_error=pos_err,
            rot_error=rot_err,
            iterations=iterations,
            converged=pos_err <= self.pos_tol and rot_err <= self.rot_tol,
            history=history,
        )

    def solve_with_seeds(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        q_seeds: list[np.ndarray] | None = None,
    ) -> IKResult:
        """여러 초기값을 시도해 가장 잘 수렴한 해를 고른다."""
        best: IKResult | None = None
        for seed in q_seeds or [self.model.qpos0[self.qpos_adr]]:
            result = self.solve(target_pos, target_quat, q_init=np.asarray(seed, dtype=float))
            if best is None:
                best = result
            else:
                score = result.pos_error + 0.05 * result.rot_error
                best_score = best.pos_error + 0.05 * best.rot_error
                if score < best_score:
                    best = result
            if best.converged:
                break
        assert best is not None
        return best

    # ------------------------------------------------------------- 궤적 생성
    def interpolate_joint_path(
        self, q_start: np.ndarray, q_goal: np.ndarray, steps: int, smooth: bool = True
    ) -> np.ndarray:
        """관절공간 보간. steps+1 개의 관절각을 돌려준다.

        smooth=True면 양 끝 속도가 0인 3차 에르미트 곡선을 써서 출발과 도착에서
        부드럽게 가감속한다. 시연 궤적의 시작·끝이 툭 끊기지 않게 하려는 것이다.
        """
        steps = max(int(steps), 1)
        if smooth and CubicHermiteSpline is not None:
            curve = CubicHermiteSpline([0.0, 1.0], [0.0, 1.0], [0.0, 0.0])
            t = curve(np.linspace(0.0, 1.0, steps + 1)).reshape(-1, 1)
        else:
            t = np.linspace(0.0, 1.0, steps + 1)[:, None]
        return (1.0 - t) * np.asarray(q_start, dtype=float) + t * np.asarray(q_goal, dtype=float)

    def interpolate_cartesian_path(
        self,
        pos_start: np.ndarray,
        pos_goal: np.ndarray,
        quat_goal: np.ndarray,
        q_start: np.ndarray,
        steps: int,
    ) -> list[IKResult]:
        """직선 경로를 따라가며 매 단계 역기구학을 푼다. 이전 해를 다음 초기값으로 쓴다."""
        steps = max(int(steps), 1)
        results: list[IKResult] = []
        q = np.asarray(q_start, dtype=float)
        for i in range(1, steps + 1):
            alpha = i / steps
            pos = (1.0 - alpha) * np.asarray(pos_start, dtype=float) + alpha * np.asarray(pos_goal, dtype=float)
            res = self.solve(pos, quat_goal, q_init=q)
            q = res.q
            results.append(res)
        return results


# ---------------------------------------------------------------- 파지/적재 계획
#: 그리퍼가 완전히 열린 값과 큐브를 물었을 때의 값(관절 병진량, m)
GRIPPER_OPEN = 0.028
GRIPPER_CLOSED = 0.0

#: 파지 자세. 손끝이 큐브 위 24mm에 오면 손가락 패드가 큐브 높이의 아래 2/3를 덮는다.
GRASP_TCP_Z = 0.024
APPROACH_TCP_Z = 0.135
LIFT_TCP_Z = 0.150
PLACE_TCP_Z = 0.031
RETREAT_TCP_Z = 0.160


@dataclass
class Waypoint:
    """계획의 한 지점. pos가 None이면 관절공간에서 home_q로 돌아간다."""

    name: str
    pos: np.ndarray | None
    steps: int
    grip: float
    quat: np.ndarray | None = None
    tolerance: float = 0.0015


def build_pick_place_plan(
    cube_xy: tuple[float, float] | np.ndarray,
    cube_yaw: float,
    tray_xy: tuple[float, float] | np.ndarray,
    grasp_z: float = GRASP_TCP_Z,
    approach_z: float = APPROACH_TCP_Z,
    lift_z: float = LIFT_TCP_Z,
    place_z: float = PLACE_TCP_Z,
    retreat_z: float = RETREAT_TCP_Z,
    open_grip: float = GRIPPER_OPEN,
    closed_grip: float = GRIPPER_CLOSED,
) -> list[Waypoint]:
    """큐브 하나를 트레이로 옮기는 지점 목록을 만든다.

    큐브가 놓인 방향(yaw)에 그리퍼 손가락을 나란히 맞추기 위해 파지 자세의
    회전만 큐브 yaw를 쓰고, 옮기는 동안에는 그 자세를 유지한다.
    """
    cx, cy = float(cube_xy[0]), float(cube_xy[1])
    tx, ty = float(tray_xy[0]), float(tray_xy[1])
    grasp_quat = down_grasp_quat(cube_yaw)
    return [
        Waypoint("approach", np.array([cx, cy, approach_z]), 12, open_grip, grasp_quat, 0.004),
        Waypoint("descend", np.array([cx, cy, grasp_z]), 8, open_grip, grasp_quat, 0.0015),
        Waypoint("close", np.array([cx, cy, grasp_z]), 6, closed_grip, grasp_quat, 0.0030),
        Waypoint("lift", np.array([cx, cy, lift_z]), 10, closed_grip, grasp_quat, 0.004),
        Waypoint("transfer", np.array([tx, ty, lift_z]), 16, closed_grip, grasp_quat, 0.004),
        Waypoint("lower", np.array([tx, ty, place_z]), 8, closed_grip, grasp_quat, 0.0015),
        Waypoint("release", np.array([tx, ty, place_z]), 5, open_grip, grasp_quat, 0.004),
        Waypoint("retreat", np.array([tx, ty, retreat_z]), 10, open_grip, grasp_quat, 0.004),
        Waypoint("return", None, 8, open_grip, None, 0.0),
    ]


def iterate_plan_actions(
    env,
    plan: list[Waypoint],
    q_start: np.ndarray | None = None,
    max_attempts: int = 3,
):
    """계획을 따라가며 매 제어 스텝의 행동(관절 목표각 6차원)을 하나씩 내놓는다.

    위치 서보는 중력 때문에 목표각과 실제 손끝 위치 사이에 몇 mm의 정상상태 오차가
    남는다. 그래서 한 지점에 도착한 뒤 실제 손끝 위치를 측정해 그만큼 목표를 밀어
    주고 다시 따라가는 보정을 되풀이한다(최대 `max_attempts`회).

    호출하는 쪽은 값을 받은 즉시 한 스텝을 진행해야 한다. 제너레이터는 다음 값을
    만들 때 그때의 실제 관절각과 손끝 위치를 읽기 때문이다.
    """
    home_q = np.asarray(q_start if q_start is not None else env.home_q, dtype=float)
    for waypoint in plan:
        if waypoint.pos is None:
            start = env.current_q()
            path = env.ik.interpolate_joint_path(start, home_q, waypoint.steps)
            for row in path[1:]:
                action = np.concatenate([row[:5], [waypoint.grip]])
                yield action
            continue

        target = np.array(waypoint.pos, dtype=float)
        for _attempt in range(max_attempts):
            result = env.ik.solve(target, waypoint.quat, q_init=env.current_q())
            if not result.converged and result.pos_error > 0.02:
                raise RuntimeError(
                    f"역기구학이 목표에 닿지 못했다: {waypoint.name} "
                    f"(위치 오차 {result.pos_error * 1000:.1f}mm)"
                )
            path = env.ik.interpolate_joint_path(env.current_q(), result.q, waypoint.steps)
            for row in path[1:]:
                action = np.concatenate([row[:5], [waypoint.grip]])
                yield action
            error = np.array(waypoint.pos, dtype=float) - env.tcp_pos
            if float(np.linalg.norm(error)) <= waypoint.tolerance:
                break
            target = np.array(waypoint.pos, dtype=float) + error
