"""리더-팔로워 텔레옵 인터페이스와 관절 매핑.

리더(사람이 손으로 잡는 쪽)에서 읽은 6개 관절값을 팔로워(움직이는 쪽)의 목표각으로
바꾸는 일을 맡는다. 실제 하드웨어를 붙일 때는 `lerobot-teleoperate`가 이 역할을
대신하지만, 이 프로젝트에서는 같은 규칙을 코드로 고정해 두고 시뮬레이션과
데이터 기록이 같은 매핑을 쓰도록 맞춘다.

매핑 규칙
    팔로워 목표 = sign * (리더 값 - 중립값) * scale + offset

    sign   리더와 팔로워의 조립 방향이 반대인 축을 뒤집는다(drive_mode).
    scale  리더 한 단위가 팔로워에서 몇 라디안인지 정한다. 같은 기구라면 1.0이다.
    offset 리더의 중립 자세를 팔로워의 특정 자세에 대응시킨다.

캘리브레이션 파일
    `lerobot-calibrate`가 남기는 것과 같은 항목(관절별 homing_offset, drive_mode,
    range_min, range_max)을 담은 JSON을 읽고 쓴다. 각도 단위는 도(degree)다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .ik import ARM_JOINT_NAMES

#: 키보드로 조작할 때 관절별 이동 크기(rad). 누르고 있는 동안 이만큼씩 목표가 움직인다.
KEYBOARD_STEP = 0.05
#: 그리퍼 개폐 단위(m)
KEYBOARD_GRIPPER_STEP = 0.004

#: 기본 키 배치. 실제 터미널에서는 같은 키를 눌러도 된다.
KEY_BINDINGS: dict[str, tuple[str, float]] = {
    "a": ("joint1", -KEYBOARD_STEP),
    "d": ("joint1", +KEYBOARD_STEP),
    "s": ("joint2", -KEYBOARD_STEP),
    "w": ("joint2", +KEYBOARD_STEP),
    "q": ("joint3", -KEYBOARD_STEP),
    "e": ("joint3", +KEYBOARD_STEP),
    "z": ("joint4", +KEYBOARD_STEP),
    "x": ("joint4", -KEYBOARD_STEP),
    "c": ("joint5", -KEYBOARD_STEP),
    "v": ("joint5", +KEYBOARD_STEP),
    "f": ("gripper", +KEYBOARD_GRIPPER_STEP),
    "g": ("gripper", -KEYBOARD_GRIPPER_STEP),
}


@dataclass
class JointMapping:
    """관절 하나하나의 부호·배율·오프셋을 담는다."""

    names: tuple[str, ...] = ARM_JOINT_NAMES
    sign: np.ndarray = field(default_factory=lambda: np.ones(6))
    scale: np.ndarray = field(default_factory=lambda: np.ones(6))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(6))
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.sign = np.asarray(self.sign, dtype=float).reshape(-1)
        self.scale = np.asarray(self.scale, dtype=float).reshape(-1)
        self.offset = np.asarray(self.offset, dtype=float).reshape(-1)
        size = len(self.names)
        for name in ("sign", "scale", "offset"):
            value = getattr(self, name)
            if value.size != size:
                raise ValueError(f"{name} 크기가 {value.size}이다(기대값 {size})")
        if self.lower is not None:
            self.lower = np.asarray(self.lower, dtype=float)
        if self.upper is not None:
            self.upper = np.asarray(self.upper, dtype=float)

    # ------------------------------------------------------------- 변환
    def to_follower(self, leader_values: np.ndarray) -> np.ndarray:
        """리더 6값(라디안)을 팔로워 목표각으로 바꾼다."""
        values = np.asarray(leader_values, dtype=float).reshape(-1)
        if values.size != len(self.names):
            raise ValueError(f"리더 값이 {values.size}개다(기대값 {len(self.names)}).")
        target = self.sign * values * self.scale + self.offset
        if self.lower is not None and self.upper is not None:
            target = np.clip(target, self.lower, self.upper)
        return target

    def to_leader(self, follower_values: np.ndarray) -> np.ndarray:
        """팔로워 관절각을 리더 값으로 되돌린다(표시·기록용)."""
        values = np.asarray(follower_values, dtype=float).reshape(-1)
        return (values - self.offset) / (self.sign * self.scale)

    def describe(self) -> list[dict]:
        return [
            {
                "joint": name,
                "sign": float(self.sign[i]),
                "scale": float(self.scale[i]),
                "offset": float(self.offset[i]),
            }
            for i, name in enumerate(self.names)
        ]

    # ------------------------------------------------------------- 캘리브레이션
    @classmethod
    def from_calibration(cls, data: dict, degrees: bool = True) -> JointMapping:
        """`lerobot-calibrate`가 남기는 형식의 사전에서 매핑을 만든다.

        각 항목은 `homing_offset`, `drive_mode`(0 또는 1), `range_min`, `range_max`를
        가진다. 도 단위 값을 라디안으로 바꿔 중립값(offset)과 부호를 계산한다.
        """
        sign, scale, offset, lower, upper = [], [], [], [], []
        names = []
        for name in ARM_JOINT_NAMES:
            entry = data.get(name, {})
            names.append(name)
            drive = int(entry.get("drive_mode", 0))
            sign.append(-1.0 if drive else 1.0)
            scale.append(math.pi / 180.0 if degrees else 1.0)
            offset.append(0.0)
            if "range_min" in entry and "range_max" in entry:
                lo = float(entry["range_min"]) * (math.pi / 180.0 if degrees else 1.0)
                hi = float(entry["range_max"]) * (math.pi / 180.0 if degrees else 1.0)
                lower.append(min(lo, hi))
                upper.append(max(lo, hi))
        mapping = cls(
            names=tuple(names),
            sign=np.array(sign),
            scale=np.array(scale),
            offset=np.array(offset),
            lower=np.array(lower) if lower else None,
            upper=np.array(upper) if upper else None,
        )
        return mapping

    @classmethod
    def calibrate_from_samples(cls, samples: np.ndarray, follower_ranges: np.ndarray) -> JointMapping:
        """리더를 끝까지 움직여 모은 표본으로 배율과 오프셋을 맞춘다.

        samples는 (n, 6) 리더 값, follower_ranges는 (6, 2) 팔로워 관절 한계(rad)다.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or samples.shape[1] != len(ARM_JOINT_NAMES):
            raise ValueError("samples는 (n, 6) 모양이어야 한다.")
        leader_span = samples.max(axis=0) - samples.min(axis=0)
        follower_span = np.asarray(follower_ranges, dtype=float)[:, 1] - np.asarray(follower_ranges, dtype=float)[:, 0]
        scale = np.divide(follower_span, leader_span, out=np.ones_like(leader_span), where=leader_span > 1e-6)
        leader_mid = (samples.max(axis=0) + samples.min(axis=0)) / 2.0
        follower_mid = (np.asarray(follower_ranges, dtype=float)[:, 1] + np.asarray(follower_ranges, dtype=float)[:, 0]) / 2.0
        offset = follower_mid - scale * leader_mid
        return cls(names=ARM_JOINT_NAMES, scale=scale, offset=offset, lower=follower_ranges[:, 0], upper=follower_ranges[:, 1])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"joints": self.describe(), "names": list(self.names)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> JointMapping:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        joints = data["joints"] if "joints" in data else [data[n] for n in data.get("names", ARM_JOINT_NAMES)]
        return cls(
            names=tuple(data.get("names", ARM_JOINT_NAMES)),
            sign=np.array([j["sign"] for j in joints]),
            scale=np.array([j["scale"] for j in joints]),
            offset=np.array([j["offset"] for j in joints]),
        )


class LeaderSource(Protocol):
    """리더에서 관절값 6개를 읽는 최소 인터페이스."""

    def read(self) -> np.ndarray:  # pragma: no cover - 프로토콜
        ...


class KeyboardTeleop:
    """키 입력을 관절 목표각으로 바꾸는 상태 기계.

    실제 터미널 입력은 `feed()`로 넣는다. 이렇게 분리해 두면 TTY가 없는 곳에서도
    같은 규칙으로 시험할 수 있다.
    """

    def __init__(self, home_q: np.ndarray, lower: np.ndarray | None = None, upper: np.ndarray | None = None) -> None:
        self.home_q = np.asarray(home_q, dtype=float).copy()
        self.lower = None if lower is None else np.asarray(lower, dtype=float)
        self.upper = None if upper is None else np.asarray(upper, dtype=float)
        self.target = self.home_q.copy()
        self.pressed: set[str] = set()

    def reset(self) -> None:
        self.target = self.home_q.copy()
        self.pressed.clear()

    def feed(self, key: str, pressed: bool = True) -> None:
        """키를 누르거나 뗀 상태를 알린다."""
        key = key.lower()
        if pressed:
            self.pressed.add(key)
        else:
            self.pressed.discard(key)

    def press_once(self, key: str) -> np.ndarray:
        """키 하나를 한 번 누른 것으로 처리하고 새 목표각을 돌려준다."""
        entry = KEY_BINDINGS.get(key.lower())
        if entry is None:
            return self.action()
        joint, delta = entry
        index = ARM_JOINT_NAMES.index(joint)
        self.target[index] += delta
        self._clip()
        return self.action()

    def update(self) -> np.ndarray:
        """지금 눌려 있는 키를 모두 반영한 목표각을 돌려준다."""
        for key in list(self.pressed):
            entry = KEY_BINDINGS.get(key)
            if entry is None:
                continue
            joint, delta = entry
            self.target[ARM_JOINT_NAMES.index(joint)] += delta
        self._clip()
        return self.action()

    def _clip(self) -> None:
        if self.lower is not None and self.upper is not None:
            self.target = np.clip(self.target, self.lower, self.upper)

    def action(self) -> np.ndarray:
        return self.target.copy()

    def instructions(self) -> str:
        """키 안내 문구."""
        return (
            "a/d 베이스 회전, s/w 어깨, q/e 팔꿈치, z/x 손목 굽힘, c/v 손목 회전, "
            "f/g 그리퍼 열기·닫기, r 처음 자세로, Enter 한 스텝 진행"
        )


@dataclass
class TeleopSession:
    """환경과 리더를 이어 붙이는 얇은 껍데기."""

    env: object
    mapping: JointMapping = field(default_factory=JointMapping)

    def leader_action(self, leader_values: np.ndarray) -> np.ndarray:
        return self.mapping.to_follower(leader_values)

    def step(self, leader_values: np.ndarray, render: bool = True):
        """리더 값 하나를 받아 환경을 한 스텝 진행한다."""
        action = self.leader_action(leader_values)
        observation, reward, terminated, info = self.env.step(action)
        return observation, reward, terminated, info, action

    def replay_action(self, follower_q: np.ndarray) -> np.ndarray:
        """기록된 팔로워 관절각을 그대로 목표로 쓴다(재생용)."""
        return np.asarray(follower_q, dtype=float).copy()


def run_terminal_teleop(env, mapping: JointMapping | None = None, max_steps: int = 100000) -> None:
    """터미널에서 키를 눌러 시뮬레이터를 조작한다.

    POSIX TTY에서만 동작한다. 창이나 별도 프로그램 없이 확인할 수 있게 둔 보조 도구이며,
    실제 리더 암을 붙일 때는 `lerobot-teleoperate`를 쓴다.
    """
    import sys
    import termios
    import tty

    if not sys.stdin.isatty():
        raise RuntimeError("터미널(TTY)에서만 키 조작을 쓸 수 있다.")

    teleop = KeyboardTeleop(env.home_q, env.joint_low, env.joint_high)
    env.reset(randomize=False)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    print(teleop.instructions())
    try:
        tty.setcbreak(fd)
        steps = 0
        while steps < max_steps:
            key = sys.stdin.read(1)
            if key in ("\r", "\n"):
                observation, reward, terminated, info = env.step(teleop.update())
                steps += 1
                if info.get("success"):
                    print("성공 판정: 트레이에 놓였다.")
                    break
            elif key == "r":
                teleop.reset()
            elif key in ("\x03", "\x04"):
                break
            else:
                teleop.press_once(key)
            print(f"\r목표 {np.round(teleop.action(), 2)}  ", end="", flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
