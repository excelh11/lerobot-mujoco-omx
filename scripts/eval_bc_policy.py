#!/usr/bin/env python3
"""학습한 행동 복제 정책을 MuJoCo 환경에서 실제로 돌려 성공률을 확인한다.

    python scripts/eval_bc_policy.py
    python scripts/eval_bc_policy.py --policy models/bc_policy.npz --random 20 --seed 3

고정 자리 5회와 무작위 자리 20회에서 정책을 실행하고, 파지(Pick) 뒤 트레이 적재(Place)가
자동 성공 판정으로 True가 되는지 센다. 성공 장면은 `docs/eval_bc_success.png`로 남긴다.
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

from il_mujoco.bc_policy import ActionChunkPolicy, evaluate_policy, measure_tray
from il_mujoco.env import EnvConfig, PickPlaceEnv

DEFAULT_POLICY = ROOT / "models" / "bc_policy.npz"
DEFAULT_IMAGE = ROOT / "docs" / "eval_bc_success.png"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="행동 복제 정책을 MuJoCo에서 평가한다.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="정책 파일(.npz).")
    parser.add_argument("--fixed", type=int, default=5, help="고정 자리 에피소드 수. 기본 5.")
    parser.add_argument("--random", type=int, default=20, help="무작위 자리 에피소드 수. 기본 20.")
    parser.add_argument("--seed", type=int, default=3, help="무작위 큐브 배치 시드.")
    parser.add_argument("--max-steps", type=int, default=200, help="에피소드당 최대 스텝.")
    parser.add_argument("--min-random-rate", type=float, default=0.9, help="무작위 성공률 하한(이보다 낮으면 실패로 본다).")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="성공 장면 이미지 경로.")
    parser.add_argument("--json", type=Path, default=None, help="평가 요약 JSON 경로(기본: 정책 파일 옆).")
    parser.add_argument("--no-image", action="store_true", help="성공 장면 이미지를 저장하지 않는다.")
    parser.add_argument("--quiet", action="store_true", help="에피소드별 출력을 줄인다.")
    return parser.parse_args(argv)


def build_montage(frames: dict[str, np.ndarray]) -> np.ndarray | None:
    """파지·적재·완료 장면을 2×2 격자 한 장으로 묶는다."""
    tiles: list[tuple[str, np.ndarray]] = []
    for key, label in (("grasp", "grasp"), ("grasp_wrist", "grasp (wrist)"), ("place", "place"), ("final", "success")):
        if key in frames:
            tiles.append((label, frames[key]))
    if not tiles:
        return None
    from PIL import Image, ImageDraw

    height, width = tiles[0][1].shape[:2]
    rows = (len(tiles) + 1) // 2
    canvas = Image.new("RGB", (width * 2, height * rows), (255, 255, 255))
    for index, (label, image) in enumerate(tiles):
        tile = Image.fromarray(np.asarray(image, dtype=np.uint8))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, 0, 96, 16], fill=(20, 20, 20))
        draw.text((6, 3), label, fill=(240, 240, 240))
        canvas.paste(tile, ((index % 2) * width, (index // 2) * height))
    return np.asarray(canvas)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    json_path = args.json or args.policy.with_name(args.policy.stem + "_eval.json")

    print("행동 복제 정책 평가")
    print("=" * 62)
    if not args.policy.exists():
        print(f"정책 파일이 없다: {args.policy}")
        print("먼저 `python scripts/train_bc_policy.py`로 정책을 학습한다.")
        return 2
    policy = ActionChunkPolicy.load(args.policy)
    description = policy.describe()
    print(
        f"  정책: {args.policy.name} · 청크 {description['horizon']} · 실행 {description['exec_steps']}스텝 · "
        f"앙상블 {description['ensemble']}개"
    )
    print(f"  입력 {description['input_dim']}차원 · 학습 데이터 {description.get('dataset', '알 수 없음')}")

    env = PickPlaceEnv(EnvConfig(render=True, render_shadows=False, seed=args.seed))
    try:
        # 카메라는 움직이지 않으므로 트레이 위치를 한 번 재 두고, 재지 못하면 학습 때 값을 쓴다.
        env.reset(randomize=False, cube_xy=(0.210, 0.000), cube_yaw=0.0, settle_steps=80)
        measured = measure_tray(env.observation()["observation.images.global"], policy.tray_reference)
        if float(np.abs(measured - policy.tray_reference).max()) > 1e-6:
            print(f"  트레이 기준 위치 측정값을 쓴다: {np.round(measured, 3).tolist()}")
        policy.tray_reference = measured

        print(f"[1] 실행: 고정 {args.fixed}회 + 무작위 {args.random}회")
        result = evaluate_policy(
            env,
            policy,
            fixed_cases=args.fixed,
            random_cases=args.random,
            seed=args.seed,
            max_steps=args.max_steps,
            progress=not args.quiet,
        )
    finally:
        env.close()

    overall, fixed, random = result["overall"], result["fixed"], result["random"]
    print("[2] 결과")
    print(
        f"  전체 성공 {overall['success']}/{overall['episodes']} ({overall['rate'] * 100:.1f}%) · "
        f"평균 트레이 오차 {overall['mean_cube_xy_error_mm']:.1f}mm"
    )
    print(f"  고정 자리 {fixed['success']}/{fixed['episodes']} · 무작위 자리 {random['success']}/{random['episodes']}")

    image_path = None
    if not args.no_image:
        montage = build_montage(result["frames"])
        if montage is not None:
            from PIL import Image

            args.image.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(montage).save(args.image)
            image_path = args.image
            print(f"  성공 장면: {image_path}")
        else:
            print("  성공 장면을 남기지 못했다(성공한 에피소드가 없다).")

    summary = {
        "policy": str(args.policy),
        "policy_description": description,
        "overall": overall,
        "fixed": fixed,
        "random": random,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "image": None if image_path is None else str(image_path),
        "episodes": result["episodes"],
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  평가 요약: {json_path}")
    print(f"처리: {summary['elapsed_s']}초")

    ok = fixed["success"] == fixed["episodes"] and random["rate"] >= args.min_random_rate
    if not ok:
        print("평가 기준을 만족하지 못했다.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
