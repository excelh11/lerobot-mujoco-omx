#!/usr/bin/env python3
"""시연 데이터셋으로 행동 복제(Behavior Cloning) 정책을 학습해 저장한다.

    python scripts/train_bc_policy.py
    python scripts/train_bc_policy.py --dataset data/omx_cube_pick_place_fixed_5 --out models/bc_policy_fixed.npz

데이터셋 폴더의 `data/*.parquet`과 `videos/observation.images.global/*.mp4`를 함께 읽어
관측(관절 6축 + 파란 큐브·초록 트레이 시각 특징 + 진행 단계)에서 다음 몇 스텝의
관절 목표각을 예측하는 앙상블을 학습하고, 가중치·정규화 통계·트레이 기준 위치를
한 파일로 저장한다.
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

from il_mujoco.bc_policy import action_error, load_training_set, train_action_chunk_policy

DEFAULT_DATASET = ROOT / "data" / "omx_cube_pick_place_random_50"
DEFAULT_OUT = ROOT / "models" / "bc_policy.npz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="시연 데이터셋으로 액션 청크 정책을 학습한다.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="LeRobotDataset v3.0 폴더.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="정책 파일(.npz) 경로.")
    parser.add_argument("--horizon", type=int, default=10, help="한 번에 예측할 스텝 수. 기본 10.")
    parser.add_argument("--exec-steps", type=int, default=5, help="예측한 청크를 그대로 실행할 스텝 수. 기본 5.")
    parser.add_argument("--ensemble", type=int, default=5, help="평균낼 MLP 개수. 기본 5.")
    parser.add_argument("--hidden", type=str, default="256,256", help="은닉층 크기. 기본 256,256.")
    parser.add_argument("--epochs", type=int, default=400, help="MLP 최대 반복 횟수. 기본 400.")
    parser.add_argument("--seed", type=int, default=0, help="앙상블 시드.")
    parser.add_argument("--summary", type=Path, default=None, help="학습 요약 JSON 경로(기본: 정책 파일 옆).")
    parser.add_argument("--error-samples", type=int, default=400, help="행동 오차를 잴 표본 수.")
    parser.add_argument("--quiet", action="store_true", help="진행 출력을 줄인다.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    hidden = tuple(int(v) for v in args.hidden.split(",") if v.strip())
    summary_path = args.summary or args.out.with_name(args.out.stem + "_train.json")

    print("행동 복제 정책 학습")
    print("=" * 62)
    print("[1] 데이터셋 읽기")
    dataset = load_training_set(args.dataset, horizon=args.horizon, verbose=not args.quiet)
    X, Y = dataset["X"], dataset["Y"]
    print(f"  표본 {X.shape[0]}개 · 입력 {X.shape[1]}차원 · 출력 {Y.shape[1]}차원(청크 {args.horizon}×6)")

    print("[2] 앙상블 학습")
    policy = train_action_chunk_policy(
        X,
        Y,
        args.horizon,
        exec_steps=args.exec_steps,
        ensemble=args.ensemble,
        hidden=hidden,
        epochs=args.epochs,
        seed=args.seed,
        tray_reference=dataset["tray_reference"],
        nominal_length=dataset["nominal_length"],
        control_hz=dataset["fps"],
        metadata={
            "dataset": str(args.dataset).replace(str(ROOT) + "/", ""),
            "dataset_episodes": len(dataset["episode_lengths"]),
            "dataset_frames": int(X.shape[0]),
            "episode_length_range": [int(min(dataset["episode_lengths"])), int(max(dataset["episode_lengths"]))],
        },
        verbose=not args.quiet,
    )
    print(f"  앙상블 {policy.describe()['ensemble']}개 · 파라미터 {policy.describe()['parameters']:,}개")

    print("[3] 저장과 확인")
    path = policy.save(args.out)
    error = action_error(policy, X, Y, args.horizon, limit=args.error_samples)
    print(f"  정책 저장: {path}")
    print(f"  한 스텝 앞 행동 오차: 평균 {error['overall_mean_abs'] * 1000:.2f} mrad (표본 {error['samples']}개)")

    summary = {
        "policy": str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path),
        "dataset": policy.metadata.get("dataset"),
        "horizon": policy.horizon,
        "exec_steps": policy.exec_steps,
        "ensemble": policy.describe()["ensemble"],
        "hidden": list(hidden),
        "epochs": args.epochs,
        "seed": args.seed,
        "samples": int(X.shape[0]),
        "nominal_length": round(policy.nominal_length, 2),
        "tray_reference": [round(float(v), 4) for v in policy.tray_reference],
        "validation_r2": policy.metadata.get("validation_r2", []),
        "iterations": policy.metadata.get("iterations", []),
        "action_error": error,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  학습 요약: {summary_path}")
    print(f"처리: {summary['elapsed_s']}초")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
