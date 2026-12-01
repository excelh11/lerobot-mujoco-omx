#!/usr/bin/env python3
"""역기구학 스크립트로 시연 에피소드를 만들어 LeRobotDataset v3.0 형식으로 저장한다.

같은 과제를 두 조건으로 나눠 만든다.

    --fixed-cube    큐브를 늘 같은 자리·같은 방향에 두고 5회
    --random-cube   큐브 위치와 방향을 매번 바꾸고 50회

    python scripts/generate_ik_demos.py --fixed-cube
    python scripts/generate_ik_demos.py --random-cube --out data/omx_cube_pick_place_random_50

두 데이터셋으로 같은 정책을 학습시키면 "시연이 얼마나 다양한가"의 효과를 비교할 수 있다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from il_mujoco.dataset_builder import DEFAULT_TASK, LeRobotDatasetWriter, inspect_dataset
from il_mujoco.env import EnvConfig, PickPlaceEnv
from il_mujoco.ik import build_pick_place_plan, iterate_plan_actions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="역기구학 시연으로 LeRobotDataset을 만든다.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed-cube", action="store_true", help="큐브를 같은 자리에 고정한다(기본 5회).")
    mode.add_argument("--random-cube", action="store_true", help="큐브 위치와 방향을 매번 바꾼다(기본 50회).")
    parser.add_argument("--episodes", type=int, default=None, help="에피소드 수(기본: 고정 5, 무작위 50).")
    parser.add_argument("--out", type=Path, default=None, help="데이터셋 폴더.")
    parser.add_argument("--fps", type=float, default=10.0, help="기록 주기(Hz). 기본 10.")
    parser.add_argument("--seed", type=int, default=20270101, help="무작위 큐브 배치 시드.")
    parser.add_argument("--max-attempts", type=int, default=3, help="서보 처짐 보정 반복 횟수.")
    parser.add_argument("--no-render", action="store_true", help="영상 없이 관절값만 기록한다.")
    parser.add_argument("--with-shadows", action="store_true", help="영상에 그림자 패스를 켠다(느려진다).")
    parser.add_argument("--skip-inspect", action="store_true", help="저장 뒤 자체 검수를 생략한다.")
    parser.add_argument("--quiet", action="store_true", help="에피소드별 출력을 줄인다.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    random_mode = args.random_cube
    episodes = args.episodes if args.episodes is not None else (50 if random_mode else 5)
    out = args.out or ROOT / "data" / (
        "omx_cube_pick_place_random_50" if random_mode else "omx_cube_pick_place_fixed_5"
    )
    render = not args.no_render
    task = DEFAULT_TASK

    env = PickPlaceEnv(
        EnvConfig(render=render, render_shadows=args.with_shadows, control_hz=args.fps, seed=args.seed, max_steps=400)
    )
    writer = LeRobotDatasetWriter(
        root=out,
        fps=args.fps,
        task=task,
        cameras=("global", "wrist") if render else (),
        image_size=env.config.image_size,
        state_names=env.joint_names,
        overwrite=True,
    )

    rng = np.random.default_rng(args.seed)
    summary = {"mode": "random" if random_mode else "fixed", "episodes": [], "task": task, "fps": args.fps}
    started = time.perf_counter()

    for index in range(episodes):
        if random_mode:
            cube_xy, cube_yaw = env.sample_cube_pose(rng)
        else:
            cube_xy, cube_yaw = (0.210, 0.000), 0.0
        observation = env.reset(cube_xy=cube_xy, cube_yaw=cube_yaw, settle_steps=150)
        tray_xy = env.tray_center[:2]
        plan = build_pick_place_plan(cube_xy, cube_yaw, tray_xy)
        writer.start_episode(task=task)
        for action in iterate_plan_actions(env, plan, q_start=env.current_q(), max_attempts=args.max_attempts):
            writer.add_frame(observation, action)
            env.set_joint_targets(action)
            env.physics_step()
            observation = env.observation()
        writer.save_episode()
        frames = writer.last_length
        info = env.evaluate_success()
        record = {
            "episode": index,
            "frames": frames,
            "cube_xy": [round(float(cube_xy[0]), 4), round(float(cube_xy[1]), 4)],
            "cube_yaw_deg": round(float(np.degrees(cube_yaw)), 2),
            "success": bool(info["success"]),
            "inside": bool(info["inside"]),
            "resting": bool(info["resting"]),
            "released": bool(info["released"]),
            "cube_xy_error_mm": round(float(info["metrics"]["cube_xy_error"]) * 1000, 2),
        }
        summary["episodes"].append(record)
        if not args.quiet:
            print(
                f"[{index + 1:3d}/{episodes}] 큐브 ({record['cube_xy'][0]:.3f}, {record['cube_xy'][1]:.3f}) "
                f"yaw {record['cube_yaw_deg']:6.1f}도  {record['frames']:3d}프레임  성공 {record['success']}"
            )

    writer.finalize()
    env.close()

    successes = sum(1 for e in summary["episodes"] if e["success"])
    summary["success_count"] = successes
    summary["success_rate"] = round(successes / len(summary["episodes"]), 4) if summary["episodes"] else 0.0
    summary["frame_counts"] = [e["frames"] for e in summary["episodes"]]
    summary["elapsed_s"] = round(time.perf_counter() - started, 2)
    summary["root"] = str(out)

    report = None
    if not args.skip_inspect:
        report = inspect_dataset(out, check_video_frames=render, expect_cameras=2 if render else 0)
        summary["inspection"] = {k: v for k, v in report.items() if k not in ("info", "episode_lengths")}

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(f"저장 위치: {out}")
    print(f"에피소드 {len(summary['episodes'])}개, 성공 {successes}개 ({summary['success_rate'] * 100:.1f}%)")
    print(f"프레임 수: 최소 {min(summary['frame_counts'])}, 최대 {max(summary['frame_counts'])}")
    if report is not None:
        print(f"자체 검수: {'통과' if report['ok'] else '실패'}")
        for problem in report["problems"]:
            print(f"  - {problem}")
    print(f"처리: {summary['elapsed_s']}초")
    return 0 if (report is None or report["ok"]) and successes == len(summary["episodes"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
