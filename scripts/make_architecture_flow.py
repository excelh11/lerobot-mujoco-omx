#!/usr/bin/env python3
"""docs/architecture_flow.png — 데이터가 흐르는 순서를 한 장으로 그린다.

흰 배경에 네이비 선, 주황 포인트만 쓰는 단순 선화다. 상자 하나에 한 가지만 적고,
화살표에 무엇이 오가는지 적어 둔다.

    python scripts/make_architecture_flow.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b2a4a"
NAVY_LIGHT = "#5a6b8c"
ORANGE = "#e8671c"
INK = "#22262e"
GREY = "#8a93a3"

FONT_CANDIDATES = [
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    str(ROOT.parent.parent / "assets" / "fonts" / "NotoSansKR-VF.ttf"),
    str(ROOT / "assets" / "fonts" / "NotoSansKR-VF.ttf"),
]


def pick_font() -> str | None:
    from matplotlib import font_manager

    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            return font_manager.FontProperties(fname=str(path)).get_name()
    return None


def box(ax, x, y, w, h, title, lines, accent=False) -> None:
    """제목 한 줄과 설명 세 줄을 가진 상자를 그린다."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.010,rounding_size=0.018",
            linewidth=1.8 if accent else 1.2,
            edgecolor=ORANGE if accent else NAVY,
            facecolor="white",
            zorder=3,
        )
    )
    ax.text(x, y + h / 2 - 0.038, title, ha="center", va="top", fontsize=12.0, color=INK, fontweight="bold", zorder=4)
    for index, line in enumerate(lines):
        ax.text(
            x,
            y + h / 2 - 0.092 - index * 0.050,
            line,
            ha="center",
            va="top",
            fontsize=9.6,
            color=NAVY_LIGHT if index == 0 else GREY,
            zorder=4,
        )


def arrow(ax, start, end, label="", curve=0.0, color=ORANGE, offset=0.020) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color=color,
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=1,
            shrinkB=1,
            zorder=2,
        )
    )
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(
            mx,
            my + offset,
            label,
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=color,
            zorder=5,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"),
        )


def main() -> int:
    font_name = pick_font()
    if font_name:
        plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13.6, 6.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 위쪽 줄: 장면 → 시연 → 데이터셋 → 학습
    top_y, top_h, top_w = 0.700, 0.280, 0.176
    top_x = [0.110, 0.338, 0.566, 0.794]
    box(ax, top_x[0], top_y, top_w, top_h, "MuJoCo 장면", ["책상 · 큐브 30mm", "트레이 80mm", "카메라 global · wrist"])
    box(ax, top_x[1], top_y, top_w, top_h, "시연 생성", ["역기구학 Pick → Place", "텔레옵 관절 매핑", "에피소드 단위 기록"])
    box(ax, top_x[2], top_y, top_w, top_h, "LeRobotDataset v3.0", ["parquet 관절·행동", "mp4 카메라 2대", "meta 에피소드 경계"])
    box(ax, top_x[3], top_y, top_w, top_h, "ACT 학습", ["action chunk 20 × 6", "vision + state", "lerobot-train"], accent=True)

    gap = top_x[1] - top_x[0] - top_w
    for left, label in zip(top_x[:-1], ("관측", "기록", "학습")):
        arrow(ax, (left + top_w / 2 + 0.004, top_y), (left + top_w / 2 + gap - 0.004, top_y), label)

    # 아래쪽 줄: 평가 → 성공 판정 → 관측·행동 → 장면으로 복귀
    bottom_y, bottom_h = 0.280, 0.265
    box(ax, 0.794, bottom_y, top_w, bottom_h, "정책 평가", ["lerobot-rollout", "성공 판정 자동", "실물 · 시뮬"])
    box(ax, 0.470, bottom_y, 0.300, bottom_h, "관측 · 행동", ["관절 6 + 카메라 2", "관절 목표각 6", "초당 10스텝"])
    box(ax, 0.148, bottom_y, 0.190, bottom_h, "성공 판정 규칙", ["트레이 안쪽 ±22mm", "바닥에 놓임", "그리퍼 분리"])

    arrow(ax, (0.794 - top_w / 2 - 0.006, bottom_y + 0.030), (0.470 + 0.150 + 0.006, bottom_y + 0.030), "행동")
    arrow(ax, (0.320, bottom_y), (0.244, bottom_y), "판정")
    arrow(ax, (0.128, bottom_y + bottom_h / 2 + 0.004), (0.104, top_y - top_h / 2 - 0.012), "", curve=-0.16)
    ax.text(0.070, (bottom_y + bottom_h / 2 + top_y - top_h / 2) / 2 + 0.02, "다음 스텝", ha="center", fontsize=8.4, color=ORANGE, zorder=5)

    ax.text(0.5, 0.955, "모방학습 데이터가 흐르는 순서", ha="center", va="center", fontsize=15.5, color=INK, fontweight="bold")
    ax.plot([0.305, 0.695], [0.918, 0.918], color=NAVY, linewidth=1.8, solid_capstyle="round")

    ax.text(
        0.5,
        0.048,
        "시연으로 만든 데이터가 학습을 거쳐 다시 같은 장면에서 평가되고, 그 결과가 다음 시연으로 이어진다.",
        ha="center",
        va="center",
        fontsize=9.8,
        color=GREY,
    )

    out = ROOT / "docs" / "architecture_flow.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"저장: {out}")
    print(f"폰트: {font_name or '기본값(한글 깨질 수 있음)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
