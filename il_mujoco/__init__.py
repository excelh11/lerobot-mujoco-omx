"""MuJoCo 위의 모방학습 프로젝트 패키지.

    env       MuJoCo 환경 래퍼(관측·행동 규격, 자동 성공 판정)
    ik        Damped Least Squares 역기구학과 파지·적재 계획
    teleop    리더-팔로워 관절 매핑과 텔레옵 인터페이스
    dataset_builder  LeRobotDataset v3.0 기록기와 검수 도구
    bc_policy 행동 복제 정책(시각 특징, 앙상블 학습, 폐루프 실행)
"""

from .env import EnvConfig, PickPlaceEnv
from .ik import PoseIK, build_pick_place_plan, down_grasp_quat, iterate_plan_actions

__all__ = [
    "EnvConfig",
    "PickPlaceEnv",
    "PoseIK",
    "build_pick_place_plan",
    "down_grasp_quat",
    "iterate_plan_actions",
]
