#!/usr/bin/env python3
"""모델·카메라·과제를 실제로 돌려 확인한다.

확인 항목
    1. 장면 XML이 MuJoCo로 컴파일되는가 (관절 6개, 액추에이터 6개, 카메라 2대)
    2. 중력만 걸어 두었을 때 큐브가 책상에 가라앉거나 튀지 않는가
    3. global·wrist 카메라가 오프스크린으로 렌더링되는가 (결과 이미지 저장)
    4. 역기구학으로 큐브를 집어 트레이에 놓고, 자동 성공 판정이 True가 되는가

    python scripts/check_imitation_physics.py

결과 이미지는 `docs/`에 저장된다.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from il_mujoco.env import CUBE_HALF, EnvConfig, PickPlaceEnv
from il_mujoco.ik import build_pick_place_plan, iterate_plan_actions

DOCS = ROOT / "docs"
failures: list[str] = []


def check(condition: bool, message: str, detail: str = "") -> bool:
    status = "ok  " if condition else "FAIL"
    print(f"  {status} {message}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(message)
    return bool(condition)


def save_image(image: np.ndarray, name: str) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    path = DOCS / name
    Image.fromarray(image).save(path)
    return path


def main() -> int:
    print("모방학습 장면 실측 검증")
    print("=" * 62)

    print("[1] 모델 컴파일")
    env = PickPlaceEnv(EnvConfig(render=True, render_shadows=True, max_steps=400))
    model = env.model
    check(model.nu == 6, "액추에이터 6개", f"nu={model.nu}")
    check(model.ncam == 2, "카메라 2대", f"ncam={model.ncam}")
    robot_dofs = 6
    check(model.nq == robot_dofs + 1 + 7, "관절 자유도 구성(팔 6 + 큐브 자유관절 7 + 대칭 손가락 1)", f"nq={model.nq}")
    check(model.neq == 1, "손가락 대칭 제약 1개", f"neq={model.neq}")

    print("[2] 중력 정착")
    env.reset(randomize=False, cube_xy=(0.21, 0.0), cube_yaw=0.0, settle_steps=300)
    cube = env.cube_pos
    check(abs(cube[2] - CUBE_HALF) < 0.003, "큐브가 책상 높이에 정착", f"z={cube[2] * 1000:.2f}mm")
    speed = float(np.linalg.norm(env.data.qvel[env.cube_dof_adr : env.cube_dof_adr + 3]))
    check(speed < 1e-3, "큐브가 떠 있지 않고 멈춰 있음", f"|v|={speed:.2e} m/s")

    print("[3] 카메라 렌더링")
    observation = env.observation()
    for camera in ("global", "wrist"):
        image = observation[f"observation.images.{camera}"]
        std = float(image.std())
        path = save_image(image, f"preview_{camera}.png")
        check(image.shape == (240, 320, 3), f"{camera} 카메라 320x240 RGB", f"shape={image.shape}")
        check(std > 8.0, f"{camera} 화면에 내용이 있음", f"std={std:.1f}, 저장={path.name}")

    print("[4] 역기구학 파지(Pick) → 적재(Place)")
    cube_xy, cube_yaw = (0.21, 0.0), 0.0
    observation = env.reset(randomize=False, cube_xy=cube_xy, cube_yaw=cube_yaw, settle_steps=200)
    tray_xy = env.tray_center[:2]
    plan = build_pick_place_plan(cube_xy, cube_yaw, tray_xy)
    frames: list[np.ndarray] = []
    steps = 0
    max_steps = 400
    closest = {"distance": 10.0, "wrist": None, "global": None}
    for action in iterate_plan_actions(env, plan, q_start=env.current_q(), max_attempts=3):
        env.set_joint_targets(action)
        env.physics_step()
        observation = env.observation()
        steps += 1
        distance = float(np.linalg.norm(env.tcp_pos - env.cube_pos))
        if steps <= 45 and distance < closest["distance"]:
            closest["distance"] = distance
            closest["wrist"] = observation["observation.images.wrist"]
            closest["global"] = observation["observation.images.global"]
        if steps % 12 == 0:
            frames.append(observation["observation.images.global"])
        if steps >= max_steps:
            break
    info = env.evaluate_success()
    print(
        f"       스텝 {steps}회, 큐브 위치 {np.round(info['cube_pos'] * 1000, 1).tolist()}mm, "
        f"트레이와 거리 {info['metrics']['cube_xy_error'] * 1000:.2f}mm"
    )
    check(info["inside"], "큐브 중심이 트레이 안쪽", f"오차 {info['metrics']['cube_xy_error'] * 1000:.1f}mm")
    check(info["resting"], "큐브가 트레이 바닥에 놓임", f"z={info['cube_pos'][2] * 1000:.1f}mm")
    check(info["released"], "그리퍼가 큐브에서 분리", f"거리 {info['metrics']['tcp_cube_distance'] * 1000:.1f}mm")
    check(info["success"], "자동 성공 판정 True")

    if frames:
        strip = np.concatenate(frames[:8], axis=1)
        path = save_image(strip, "sequence_pick_place.png")
        print(f"       진행 장면 {len(frames[:8])}컷 저장: {path.name}")
    if closest["wrist"] is not None:
        save_image(closest["wrist"], "preview_wrist_grasp.png")
        save_image(closest["global"], "preview_global_grasp.png")
        print(f"       파지 순간 두 카메라 저장 (손끝-큐브 {closest['distance'] * 1000:.1f}mm)")

    env.close()
    print("=" * 62)
    if failures:
        print(f"실패 {len(failures)}건: {failures}")
        return 1
    print("모든 항목 통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
