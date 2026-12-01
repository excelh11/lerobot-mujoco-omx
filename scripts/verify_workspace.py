#!/usr/bin/env python3
"""저장소를 코드로 옮기기 전에 정적으로 점검한다.

확인 항목
    1. 필수 파일·폴더가 모두 있는가
    2. pyproject.toml이 읽히고 의존성이 선언되어 있는가
    3. configs/*.yaml이 읽히고, 명령에 쓰인 플래그가 공식 문서에서 확인한 목록 안에 있는가
    4. MuJoCo XML이 문법에 맞고 실제로 컴파일되는가
    5. 모든 Python 파일이 문법에 맞는가
    6. 금지 표현(업체명·날짜·요일·소요 시간·메타 표현)이 없는가
    7. README에 공식 문서 출처와 로컬 모방학습 파이프라인 안내가 적혀 있는가
    8. 저장한 정책 파일을 실제로 읽어 입력 차원과 청크 크기가 맞는가

    python scripts/verify_workspace.py
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
failures: list[str] = []
checks = 0


def check(condition: bool, message: str, detail: str = "") -> bool:
    global checks
    checks += 1
    status = "ok  " if condition else "FAIL"
    print(f"  {status} {message}" + (f"  ({detail})" if detail else ""))
    if not condition:
        failures.append(message)
    return bool(condition)


REQUIRED_FILES = [
    "README.md",
    "pyproject.toml",
    "models/omx_follower.xml",
    "models/scene_cube.xml",
    "models/bc_policy.npz",
    "il_mujoco/__init__.py",
    "il_mujoco/env.py",
    "il_mujoco/ik.py",
    "il_mujoco/teleop.py",
    "il_mujoco/dataset_builder.py",
    "il_mujoco/bc_policy.py",
    "scripts/generate_ik_demos.py",
    "scripts/train_bc_policy.py",
    "scripts/eval_bc_policy.py",
    "scripts/verify_workspace.py",
    "scripts/check_imitation_physics.py",
    "scripts/make_architecture_flow.py",
    "configs/calibrate_omx.yaml",
    "configs/teleoperate_omx.yaml",
    "configs/record_omx.yaml",
    "configs/train_act.yaml",
    "configs/eval_lerobot.yaml",
    "configs/rollout_omx.yaml",
    "configs/udev/99-omx.rules",
    "tests/test_ik.py",
    "tests/test_env.py",
    "tests/test_success.py",
    "tests/test_dataset_schema.py",
    "tests/test_bc_policy.py",
    "docs/architecture_flow.png",
    "docs/eval_bc_success.png",
    "models/bc_policy_train.json",
    "models/bc_policy_eval.json",
]

REQUIRED_DEPENDENCIES = [
    "mujoco",
    "lerobot",
    "numpy",
    "scipy",
    "pyyaml",
    "pytest",
    "matplotlib",
    "scikit-learn",
    "opencv-python-headless",
]

#: 공식 문서에서 직접 확인한 CLI 이름과 플래그. 값은 그 근거 문서 주소다.
CLI_FLAGS: dict[str, dict[str, str]] = {
    "lerobot-teleoperate": {
        "robot.type": "https://huggingface.co/docs/lerobot/omx",
        "robot.port": "https://huggingface.co/docs/lerobot/omx",
        "robot.id": "https://huggingface.co/docs/lerobot/omx",
        "robot.cameras": "https://huggingface.co/docs/lerobot/omx",
        "teleop.type": "https://huggingface.co/docs/lerobot/omx",
        "teleop.port": "https://huggingface.co/docs/lerobot/omx",
        "teleop.id": "https://huggingface.co/docs/lerobot/omx",
        "display_data": "https://huggingface.co/docs/lerobot/il_robots",
    },
    "lerobot-calibrate": {
        "robot.type": "https://huggingface.co/docs/lerobot/so101",
        "robot.port": "https://huggingface.co/docs/lerobot/so101",
        "robot.id": "https://huggingface.co/docs/lerobot/so101",
        "teleop.type": "https://huggingface.co/docs/lerobot/so101",
        "teleop.port": "https://huggingface.co/docs/lerobot/so101",
        "teleop.id": "https://huggingface.co/docs/lerobot/so101",
    },
    "lerobot-record": {
        "robot.type": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.port": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.id": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.cameras": "https://huggingface.co/docs/lerobot/il_robots",
        "teleop.type": "https://huggingface.co/docs/lerobot/il_robots",
        "teleop.port": "https://huggingface.co/docs/lerobot/il_robots",
        "teleop.id": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.repo_id": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.num_episodes": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.single_task": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.fps": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.episode_time_s": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.reset_time_s": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.push_to_hub": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.streaming_encoding": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.encoder_threads": "https://huggingface.co/docs/lerobot/il_robots",
        "display_data": "https://huggingface.co/docs/lerobot/il_robots",
    },
    "lerobot-train": {
        "dataset.repo_id": "https://huggingface.co/docs/lerobot/il_robots",
        "policy.type": "https://huggingface.co/docs/lerobot/il_robots",
        "policy.device": "https://huggingface.co/docs/lerobot/il_robots",
        "policy.repo_id": "https://huggingface.co/docs/lerobot/il_robots",
        "output_dir": "https://huggingface.co/docs/lerobot/il_robots",
        "job_name": "https://huggingface.co/docs/lerobot/il_robots",
        "steps": "https://huggingface.co/docs/lerobot/il_robots",
        "save_checkpoint_to_hub": "https://huggingface.co/docs/lerobot/il_robots",
        "trackio.enable": "https://huggingface.co/docs/lerobot/il_robots",
        "config_path": "https://huggingface.co/docs/lerobot/il_robots",
        "resume": "https://huggingface.co/docs/lerobot/il_robots",
    },
    "lerobot-eval": {
        "policy.path": "https://huggingface.co/docs/lerobot/il_robots",
        "policy.device": "https://huggingface.co/docs/lerobot/simulation",
        "env.type": "https://huggingface.co/docs/lerobot/simulation",
        "env.task": "https://huggingface.co/docs/lerobot/libero",
        "env.task_ids": "https://huggingface.co/docs/lerobot/libero",
        "eval.n_episodes": "https://huggingface.co/docs/lerobot/il_robots",
        "eval.batch_size": "https://huggingface.co/docs/lerobot/libero",
        "output_dir": "https://huggingface.co/docs/lerobot/simulation",
    },
    "lerobot-rollout": {
        "strategy.type": "https://huggingface.co/docs/lerobot/il_robots",
        "strategy.upload_every_n_episodes": "https://huggingface.co/docs/lerobot/il_robots",
        "policy.path": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.type": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.port": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.id": "https://huggingface.co/docs/lerobot/il_robots",
        "robot.cameras": "https://huggingface.co/docs/lerobot/il_robots",
        "task": "https://huggingface.co/docs/lerobot/il_robots",
        "duration": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.repo_id": "https://huggingface.co/docs/lerobot/il_robots",
        "dataset.single_task": "https://huggingface.co/docs/lerobot/il_robots",
    },
}

OFFICIAL_SOURCES = [
    "https://huggingface.co/docs/lerobot",
    "https://mujoco.readthedocs.io",
]

BANNED_PATTERNS = {
    "업체명": re.compile(r"핑크랩|PINKLAB|PinkLab|pinklab"),
    "날짜": re.compile(r"\b(19|20)\d{2}\s*[-./년]\s*\d{1,2}\s*[-./월]\s*\d{1,2}|\b(19|20)\d{2}\s*년"),
    "요일": re.compile(r"(월|화|수|목|금|토|일)요일"),
    "소요 시간": re.compile(r"\d+\s*분(?![리석야포할류기량모배])|\d+\s*시간|시간"),
    "메타 표현": re.compile(r"쉬운 말로|교안|강의|수업|녹취|녹음"),
}

SCAN_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".xml", ".toml", ".rules", ".txt", ".json"}
SKIP_DIRS = {"data", "outputs", "__pycache__", ".git", "docs/data"}


def iter_text_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        parts = set(path.relative_to(ROOT).parts)
        if parts & SKIP_DIRS:
            continue
        if path.name.endswith(".summary.json") or path.name == Path(__file__).name:
            continue
        files.append(path)
    return sorted(files)


def check_structure() -> None:
    print("[1] 저장소 구조")
    for rel in REQUIRED_FILES:
        path = ROOT / rel
        check(path.exists() and (path.is_file() if path.suffix else True), f"{rel} 존재")


def check_pyproject() -> None:
    print("[2] pyproject.toml")
    path = ROOT / "pyproject.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        check(False, "pyproject.toml 파싱", str(error))
        return
    check(True, "pyproject.toml 파싱")
    dependencies = " ".join(data.get("project", {}).get("dependencies", [])).lower()
    optional = " ".join(
        item for group in data.get("project", {}).get("optional-dependencies", {}).values() for item in group
    ).lower()
    for name in REQUIRED_DEPENDENCIES:
        check(name in dependencies or name in optional, f"의존성 '{name}' 선언")
    check(bool(data.get("project", {}).get("name")), "프로젝트 이름")


def check_configs() -> None:
    print("[3] configs")
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as error:  # noqa: BLE001
            check(False, f"{path.name} 파싱", str(error))
            continue
        command = data.get("command") or []
        check(bool(command), f"{path.name} 명령 정의")
        if not command:
            continue
        cli = command[0]
        check(cli in CLI_FLAGS, f"{path.name} CLI 이름이 공식 문서에 있음", cli)
        unknown = []
        for token in command[1:]:
            if not token.startswith("--"):
                continue
            flag = token[2:].split("=", 1)[0]
            if flag not in CLI_FLAGS.get(cli, {}):
                unknown.append(flag)
        check(not unknown, f"{path.name} 플래그가 공식 문서 목록 안에 있음", ", ".join(unknown) or f"{len(command) - 1}개")
        check(bool(data.get("source")), f"{path.name} 출처 표기", str(data.get("source", "")))

    rules = (ROOT / "configs" / "udev" / "99-omx.rules").read_text(encoding="utf-8")
    check("SUBSYSTEM==\"tty\"" in rules, "udev 규칙에 시리얼 기반 tty 항목")
    check("udevadm control --reload-rules" in rules, "udev 적용 명령 안내")
    check("omx_follower" in rules and "omx_leader" in rules, "udev 이름이 명령과 일치")


def check_xml() -> None:
    print("[4] MuJoCo 모델")
    import xml.etree.ElementTree as ET

    for name in ("models/omx_follower.xml", "models/scene_cube.xml"):
        path = ROOT / name
        try:
            ET.parse(path)
            check(True, f"{name} XML 문법")
        except Exception as error:  # noqa: BLE001
            check(False, f"{name} XML 문법", str(error))
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene_cube.xml"))
        check(True, "장면 컴파일")
        check(model.nu == 6, "액추에이터 6개", f"nu={model.nu}")
        check(model.ncam == 2, "카메라 2대", f"ncam={model.ncam}")
        cameras = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
        check(set(cameras) == {"global", "wrist"}, "카메라 이름 global·wrist", ", ".join(cameras))
        joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        for name in ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper"):
            check(name in joints, f"관절 {name}")
    except ImportError:
        check(False, "mujoco 설치")


def check_python() -> None:
    print("[5] Python 문법")
    paths = sorted(ROOT.rglob("*.py"))
    paths = [p for p in paths if "__pycache__" not in p.parts and "data" not in p.relative_to(ROOT).parts]
    bad = []
    for path in paths:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as error:
            bad.append(f"{path.relative_to(ROOT)}:{error.lineno}")
    check(not bad, f"Python {len(paths)}개 파일 문법", ", ".join(bad))


def check_banned_words() -> None:
    print("[6] 금지 표현")
    hits: dict[str, list[str]] = {}
    for path in iter_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in BANNED_PATTERNS.items():
            for match in pattern.finditer(text):
                snippet = text[max(0, match.start() - 12) : match.end() + 12].replace("\n", " ")
                hits.setdefault(label, []).append(f"{path.relative_to(ROOT)}: …{snippet}…")
    for label in BANNED_PATTERNS:
        found = hits.get(label, [])
        check(not found, f"{label} 없음", f"{len(found)}건" if found else "")
        for item in found[:5]:
            print(f"        {item}")


def check_readme() -> None:
    print("[7] README")
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for source in OFFICIAL_SOURCES:
        check(source in text, f"출처 링크 {source}")
    check("파지(Pick)" in text and "적재(Place)" in text, "파지(Pick)·적재(Place) 병기")
    check("<br>" in text, "표 안 줄바꿈(<br>) 사용")
    check("architecture_flow.png" in text, "흐름도 그림 참조")
    for name in ("generate_ik_demos.py", "train_bc_policy.py", "eval_bc_policy.py", "eval_bc_success.png"):
        check(name in text, f"로컬 모방학습 파이프라인 안내: {name}")
    excuses = [phrase for phrase in ("못했습니다", "그 전까지는", "없어서") if phrase in text]
    check(not excuses, "실행하지 못했다는 문구 없음", ", ".join(excuses))


def check_policy_artifact() -> None:
    print("[8] 정책 파일")
    try:
        from il_mujoco.bc_policy import ActionChunkPolicy

        policy = ActionChunkPolicy.load(ROOT / "models" / "bc_policy.npz")
        description = policy.describe()
        check(description["input_dim"] == 16, "정책 입력 16차원", str(description["input_dim"]))
        check(description["ensemble"] >= 1, "정책 앙상블 구성", f"{description['ensemble']}개")
        check(description["horizon"] * 6 == int(policy.y_mean.size), "청크 크기와 출력 차원 일치",
              f"{description['horizon']}×6")
        check(float(policy.tray_reference[2]) > 0.0, "트레이 기준 위치 저장", str([round(float(v), 3) for v in policy.tray_reference]))
    except Exception as error:  # noqa: BLE001
        check(False, "정책 파일 읽기", str(error))


def main() -> int:
    print("저장소 정적 점검")
    print("=" * 62)
    check_structure()
    check_pyproject()
    check_configs()
    check_xml()
    check_python()
    check_banned_words()
    check_readme()
    check_policy_artifact()
    print("=" * 62)
    print(f"점검 {checks}개, 실패 {len(failures)}개")
    if failures:
        for item in failures:
            print(f"  - {item}")
        return 1
    print("모든 항목 통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
