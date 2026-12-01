# 모방학습 (Imitation Learning)

## 왜 모방학습이 필요한가

로봇 팔에게 큐브를 집어 트레이에 옮기는 일을 시킬 때, 매 동작을 좌표와 조건문으로 일일이 짜 두면 물체 위치가 조금만 어긋나도 동작이 멈추거나 빗나가기 쉽습니다. 그렇다고 처음부터 시행착오로 익히는 강화학습만 쓰자니 보상 함수를 정교하게 설계해야 하고 수많은 반복 학습이 필요합니다.

모방학습은 시연 데이터에 담긴 관측(카메라 화면과 현재 관절 상태)에서 행동(다음 목표 관절각)으로 이어지는 대응 관계를 정책이 그대로 배워 재현하는 방식입니다. 어떻게 움직여야 하는지를 시연으로 먼저 보여 주기 때문에, 복잡한 보상 설계 없이도 파지(Pick)와 적재(Place) 같은 연속 조작 동작을 훨씬 빠르게 학습시킬 수 있습니다.

## 기획 의도

이 저장소는 실물 로봇이나 리더 암을 먼저 구비하지 않아도 모방학습의 전체 흐름을 한 번에 실행하고 검증할 수 있도록 구성했습니다. MuJoCo 장면 위에서 5축 팔과 평행 그리퍼가 파란 큐브를 집어 초록 트레이에 놓는 과제를 만들고, 그 시연을 `LeRobotDataset v3.0` 규격으로 쌓은 뒤 그 데이터셋을 다시 읽어 행동 복제(Behavior Cloning) 정책을 학습하고 MuJoCo에서 폐루프로 평가해 파지(Pick) → 적재(Place) 성공까지 확인하는 과정을 하나의 코드베이스에 담았습니다.

시연은 사람이 리더 암을 잡고 움직이는 대신 역기구학 스크립트로 자동 생성하기 때문에, 같은 과제를 동일한 조건으로 몇 번이고 반복하거나 큐브 위치를 흔드는 정도만 바꿔 가며 데이터 다양성에 따른 정책 성능 차이를 직접 비교할 수 있습니다. 학습에 쓰는 관측은 두 대의 카메라 영상과 관절각 여섯 개이고 행동은 같은 여섯 관절의 목표각이며, 이 규격은 Hugging Face LeRobot의 모방학습·데이터셋 문서와 MuJoCo 공식 문서에 맞춰 두어 검증된 흐름을 그대로 GPU 환경의 ACT 정책 학습이나 실물 팔로워 제어로 확장할 수 있습니다.

![모방학습 데이터 흐름](docs/architecture_flow.png)

## 1. 실제로 돌려 확인한 결과

`scripts/check_imitation_physics.py`, `python -m unittest discover -s tests`, `scripts/verify_workspace.py`, `scripts/train_bc_policy.py`, `scripts/eval_bc_policy.py`를 이 저장소에서 그대로 실행한 결과입니다.

| 확인 항목 | 결과 | 근거 |
| --- | --- | --- |
| 장면 컴파일 | 통과<br>관절 6 · 액추에이터 6 · 카메라 2 · 등식 제약 1 | `models/scene_cube.xml` |
| 중력 정착 | 큐브 중심 z = 14.89 mm<br>속도 9.3e-11 m/s | 책상 위에 가만히 놓았을 때 |
| 카메라 렌더링 | global 표준편차 56.3<br>wrist 표준편차 67.9 | 320×240 오프스크린 |
| 역기구학 파지(Pick) → 적재(Place) | 88스텝 만에 성공 판정 True<br>트레이 중심과 거리 2.19 mm | 손끝-큐브 7.6 mm에서 파지 |
| 자동 성공 판정 | 안착 · 놓임 · 분리 모두 참 | 세 조건 동시 만족 |
| 단위 시험 | 전부 통과 | `unittest` |
| 고정 시연 데이터셋 | 5/5 성공<br>440프레임 | `data/omx_cube_pick_place_fixed_5` |
| 무작위 시연 데이터셋 | 50/50 성공<br>4,801프레임 | `data/omx_cube_pick_place_random_50` |
| 정책 학습 | 앙상블 5개 · 파라미터 427,820개<br>검증 R² 0.9847–0.9864<br>한 스텝 앞 행동 오차 4.31 mrad | `models/bc_policy_train.json` |
| 폐루프 평가 | 25/25 성공<br>고정 5/5 · 무작위 20/20<br>트레이 오차 평균 7.92 mm(최대 18.93 mm) | `models/bc_policy_eval.json` |
| 정적 점검 | 실패 0건 | `scripts/verify_workspace.py` |

![파지 순간의 3인칭 카메라](docs/preview_global_grasp.png)

![파지 순간의 손목 카메라](docs/preview_wrist_grasp.png)

학습한 정책이 스스로 파지(Pick)하고 적재(Place)를 마친 장면입니다. 왼쪽 위부터 파지 순간의 3인칭 화면, 파지 순간의 손목 화면, 트레이에 내려놓는 순간, 자동 성공 판정이 True가 된 마지막 화면입니다.

![정책이 스스로 성공한 장면](docs/eval_bc_success.png)

## 2. 저장소 구조

| 경로 | 내용 |
| --- | --- |
| `models/omx_follower.xml` | 5축 팔과 평행 그리퍼. 손목 카메라 포함<br>단독으로도 컴파일됨 |
| `models/scene_cube.xml` | 책상 · 파란 큐브(30mm) · 초록 트레이(안쪽 80mm) · 3인칭 카메라<br>`omx_follower.xml`을 include로 끌어 씀 |
| `models/bc_policy.npz` | 학습을 마친 행동 복제 정책(가중치·정규화 통계·트레이 기준 위치) |
| `il_mujoco/env.py` | MuJoCo 환경 래퍼. 관측·행동 규격, 리셋, 스텝, 자동 성공 판정 |
| `il_mujoco/ik.py` | Damped Least Squares 역기구학, 파지·적재 지점 목록, 계획 실행기 |
| `il_mujoco/teleop.py` | 리더 관절값을 팔로워 목표각으로 옮기는 매핑, 키보드 조작 상태 기계 |
| `il_mujoco/dataset_builder.py` | LeRobotDataset v3.0 기록기와 검수 도구 |
| `il_mujoco/bc_policy.py` | 행동 복제 정책. 색 분할 시각 특징, 앙상블 학습, 저장·불러오기, 폐루프 실행 |
| `scripts/generate_ik_demos.py` | 고정 5회 · 무작위 50회 시연 생성 |
| `scripts/train_bc_policy.py` | 데이터셋을 읽어 정책을 학습하고 `.npz`로 저장 |
| `scripts/eval_bc_policy.py` | 저장한 정책을 MuJoCo에서 돌려 성공률을 집계하고 성공 장면을 남김 |
| `scripts/check_imitation_physics.py` | 모델·카메라·과제 실측 검증 |
| `scripts/verify_workspace.py` | 파일·YAML·XML·문법·금지 표현·CLI 플래그 정적 검증 |
| `scripts/make_architecture_flow.py` | 위 흐름도 그림 생성 |
| `configs/` | LeRobot 공식 CLI 실행 설정과 udev 규칙 예시 |
| `tests/` | `unittest` 시험 5종 |
| `docs/` | 흐름도와 렌더링·평가 결과 이미지 |
| `data/` | 생성한 데이터셋(저장소에는 올리지 않음) |

## 3. 장면과 로봇

책상 상판이 z = 0이고, 로봇 베이스가 원점에 놓입니다. 큐브는 한 변 30mm, 질량 20g이며 중심이 (0.17–0.24, -0.08–0.05) 사이에서 방향 ±45도까지 흔들립니다. 트레이는 안쪽 한 변 80mm, 벽 높이 24mm로 월드에 고정되어 있어 밀려나지 않습니다.

| 관절 | 축 | 범위 | 링크 길이 | 액추에이터 kp |
| --- | --- | --- | --- | --- |
| `joint1` 베이스 회전 | z | ±2.94 rad | base → joint1 55 mm | 120 |
| `joint2` 어깨 | -y | -1.20 – 1.60 rad | joint1 → joint2 56 mm | 180 |
| `joint3` 팔꿈치 | -y | ±2.40 rad | joint2 → joint3 220 mm | 140 |
| `joint4` 손목 굽힘 | -y | ±1.90 rad | joint3 → joint4 200 mm | 90 |
| `joint5` 손목 회전 | x | ±3.00 rad | joint4 → joint5 68 mm | 45 |
| `gripper` 그리퍼 | ±y | 0 – 0.028 m | joint5 → tcp 62 mm | 600 |

손가락은 두 개이고, 오른쪽 손가락은 등식 제약(`finger_sync`)으로 왼쪽과 같은 값을 받아 반대 방향으로 움직입니다. 그래서 그리퍼 값 하나로 벌어짐이 정해지고, 안쪽 면 사이 거리는 24mm에서 80mm까지 열립니다.

| 카메라 | 위치 | 화각 | 쓰임 |
| --- | --- | --- | --- |
| `global` | (0.56, -0.44, 0.44) m, 책상 바깥 | 52도 | 큐브와 트레이를 함께 보는 3인칭 시점 |
| `wrist` | 손목 롤 링크에서 (5, -55, 50) mm | 80도 | 손가락 사이와 큐브를 보는 1인칭 시점 |

두 카메라 모두 320×240으로 오프스크린 렌더링합니다. 손목 카메라는 손목 롤 링크에 붙어 있어서 그리퍼가 돌면 화면도 같이 돌지만, 그 덕분에 손가락과 큐브가 화면 안에서 항상 같은 방향으로 보입니다.

## 4. 관측과 행동

| 키 | 모양 | dtype | 의미 |
| --- | --- | --- | --- |
| `observation.images.global` | (240, 320, 3) | uint8 | 3인칭 RGB |
| `observation.images.wrist` | (240, 320, 3) | uint8 | 손목 RGB |
| `observation.state` | (6,) | float32 | 관절각 `joint1`–`joint5`, `gripper` (rad) |
| `action` | (6,) | float32 | 같은 여섯 관절의 위치 서보 목표각 (rad) |

제어는 10 Hz로 돌고, 한 제어 스텝 안에서 물리 스텝(2 ms)을 50번 진행합니다. 행동은 위치 서보의 목표값으로 그대로 들어가므로, 관측은 실제 관절각이고 행동은 목표각이라는 차이가 남습니다. 이 차이가 곧 서보가 따라가는 지연이고, 정책이 배워야 하는 대상이기도 합니다.

## 5. 자동 성공 판정

사람이 화면을 보지 않아도 에피소드가 끝났는지 알 수 있도록 세 조건을 모두 만족해야 성공으로 봅니다.

| 조건 | 판정식 | 이유 |
| --- | --- | --- |
| 안착 | 큐브 중심이 트레이 중심에서 x·y 각각 22 mm 이내 | 안쪽 반폭 40 mm에서 큐브 반폭 15 mm를 뺀 25 mm보다 조금 좁게 잡음 |
| 놓임 | 큐브 중심 z가 12–28 mm이고 속도 0.05 m/s 이하 | 트레이 바닥에 앉은 높이가 22 mm이므로 그 근처에서 멈춰 있어야 함 |
| 분리 | 손끝과 큐브 중심 거리 55 mm 이상, 그리퍼 벌어짐 20 mm 이상 | 큐브를 쥔 채 끝난 에피소드를 성공으로 세지 않기 위함 |

세 조건을 따로 돌려주기 때문에, 실패한 에피소드가 "트레이에 못 넣었다"인지 "넣었는데 아직 쥐고 있다"인지 바로 구분됩니다. `tests/test_success.py`는 조건을 하나씩 어긋나게 만들어 각 항목이 실제로 결과를 뒤집는지 확인합니다.

## 6. 역기구학

손끝 자세를 목표로 주고 관절각을 반복해서 푸는 Damped Least Squares 방식입니다.

```
Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
```

`J`는 손끝의 6차원 야코비안, `e`는 위치 오차(m)와 회전 오차(rad)를 가중해 이어 붙인 6차원 벡터, `λ`는 감쇠 계수입니다. 감쇠항이 없으면 특이점 근처에서 관절각이 크게 튀는데, 이 항이 그 크기를 눌러 줍니다. 위치 오차 문턱은 0.5 mm, 회전 오차 문턱은 0.015 rad이고, 한 번의 반복에서 관절각이 0.25 rad을 넘지 않게 잘라서 넘깁니다.

이 팔은 회전 관절이 다섯 개뿐이라 6차원 자세를 모두 만족하는 자세를 항상 만들 수는 없습니다. 대신 이 과제에서 쓰는 파지 자세, 즉 손끝이 연직 아래를 향하고 손가락이 큐브 면과 나란한 자세는 다섯 축으로 정확히 도달합니다. 손끝 접근축을 아래로 두고 손가락 축을 큐브 yaw만큼 돌린 회전행렬을 목표로 주면, 베이스 회전이 방위를, 세 개의 굽힘 관절이 평면 안 위치를, 손목 회전이 손가락 방향을 맡아 잔차가 밀리미터 아래로 떨어집니다.

한 가지 더 신경 쓴 부분은 위치 서보의 처짐입니다. 운동학으로 푼 관절각을 그대로 명령하면 중력 때문에 손끝이 목표보다 몇 밀리미터 높게 멈춥니다. 그래서 계획 실행기는 한 지점에 도착할 때마다 실제 손끝 위치를 재서 그만큼 목표를 밀어 주고 다시 따라가는 보정을 되풀이합니다(최대 3회). 이 보정 덕분에 파지 높이가 1.5 mm 안쪽으로 들어오고, 50개 에피소드 모두 트레이 중심 5 mm 안에 큐브를 놓았습니다.

## 7. 시연 생성: 고정 5회와 무작위 50회

같은 과제를 두 조건으로 만들어 두었습니다. 뒤에서 같은 정책을 학습시키면 "시연이 얼마나 다양한가"의 효과만 따로 볼 수 있습니다.

| 조건 | 큐브 배치 | 에피소드 | 프레임 | 성공 | 트레이 오차 |
| --- | --- | --- | --- | --- | --- |
| 고정 | (0.210, 0.000), yaw 0도 | 5 | 440 (각 88) | 5/5 | 2.19 mm |
| 무작위 | x 0.172–0.238, y -0.079–0.040<br>yaw -43.3–44.4도 | 50 | 4,801 (83–115) | 50/50 | 0.72–4.51 mm |

```bash
python scripts/generate_ik_demos.py --fixed-cube
python scripts/generate_ik_demos.py --random-cube
```

에피소드 하나는 접근 → 하강 → 닫기 → 들어 올리기 → 트레이로 이동 → 내리기 → 놓기 → 후퇴 → 대기 자세 복귀의 아홉 구간으로 되어 있고, 구간마다 역기구학 해 사이를 관절공간에서 이어 갑니다. 선형 보간 대신 양 끝 속도가 0인 3차 에르미트 곡선을 써서 출발과 도착이 툭 끊기지 않습니다. 보정이 한 번 더 들어가는 구간이 있으면 그만큼 프레임이 늘어나므로 에피소드 길이가 83–115프레임 사이로 조금씩 달라집니다.

## 8. 데이터셋 규격

`lerobot-record`가 만드는 LeRobotDataset v3.0 구조를 그대로 따릅니다. 에피소드마다 파일을 만들지 않고, 여러 에피소드를 큰 Parquet 하나와 MP4 하나에 이어 붙인 뒤 메타데이터의 구간 정보로 잘라 씁니다.

| 경로 | 내용 |
| --- | --- |
| `meta/info.json` | 피처 정의(이름·모양·dtype), fps, 전체 길이, 경로 규칙 |
| `meta/stats.json` | 피처별 min·max·mean·std·count |
| `meta/tasks.parquet` | 자연어 과제 설명과 정수 id |
| `meta/episodes/chunk-000/file-000.parquet` | 에피소드 경계(`dataset_from_index`), 영상 구간 시각, 구간별 통계 |
| `data/chunk-000/file-000.parquet` | 프레임별 `action`·`observation.state`·`timestamp`·`index` |
| `videos/<카메라>/chunk-000/file-000.mp4` | 카메라별 영상(H.264, yuv420p) |

무작위 데이터셋의 `meta/info.json`은 `codebase_version`이 `v3.0`, `total_episodes`가 50, `total_frames`가 4,801, `fps`가 10입니다. `observation.state`와 `action`은 모양 `[6]`, dtype `float32`이고 이름은 `joint1.pos`부터 `gripper.pos`까지입니다. 카메라 피처는 dtype이 `video`, 모양이 `[240, 320, 3]`입니다. 이미지 통계는 픽셀별이 아니라 채널별로 `[[[값]]]` 세 개를 저장하는데, 이것도 원본 규격과 같은 형태입니다.

`il_mujoco/dataset_builder.py`의 `inspect_dataset()`은 기록이 끝난 뒤 파일을 다시 읽어 행 수, 에피소드 길이 합, 타임스탬프 간격, 통계 평균, 영상 프레임 수가 모두 맞는지 확인합니다. 위의 두 데이터셋은 이 검수를 통과했습니다.

## 9. 행동 복제 정책: 학습과 평가

시연 데이터셋을 그대로 읽어 정책을 학습하고, 그 정책을 MuJoCo에서 다시 돌려 성공을 확인하는 단계입니다. 세 스크립트가 데이터셋 생성 → 학습 → 폐루프 평가로 이어지고, 중간에 사람이 개입하는 곳이 없습니다.

```
generate_ik_demos.py  →  train_bc_policy.py  →  eval_bc_policy.py
데이터셋(Parquet+MP4)     정책 학습(.npz)          MuJoCo 폐루프 성공 판정
```

### 관측 16차원

정책은 손목 카메라를 쓰지 않고 `global` 한 대와 관절 상태만 봅니다. 카메라 영상은 HSV 색 범위로 파란 큐브와 초록 트레이를 찾아 그 덩어리의 통계로 줄입니다.

| 번호 | 이름 | 내용 |
| --- | --- | --- |
| 0–5 | `joint1`–`gripper` | 관절각 6개(rad) |
| 6 | `phase` | 에피소드 진행 비율. 스텝 수를 학습 때 평균 길이(96.0)로 나눈 값 |
| 7–11 | `cube.u`, `cube.v`, `cube.size`, `cube.w`, `cube.h` | 큐브 덩어리의 무게중심·면적 제곱근·외곽 너비·높이(화면 정규화) |
| 12–13 | `cube_tray.u`, `cube_tray.v` | 큐브와 트레이의 화면상 거리 |
| 14–15 | `cube_tray.dist`, `cube_tray.size_ratio` | 위 거리의 크기, 큐브와 트레이의 겉보기 크기 비 |

행동은 다음 10스텝의 관절 목표각을 이어 붙인 60차원입니다. 정책은 이를 `(10, 6)` 청크로 돌려주고, 실행기는 앞에서 5스텝을 그대로 따라간 뒤 다시 예측합니다.

### 학습

```bash
python scripts/train_bc_policy.py
```

| 항목 | 값 |
| --- | --- |
| 학습 표본 | 50개 에피소드 · 4,801프레임 |
| 입력 · 출력 | 16차원 · 60차원(청크 10×6) |
| 모델 | `MLPRegressor` 5개 앙상블(은닉 256·256), 파라미터 427,820개 |
| 검증 R² | 0.9847 – 0.9864 |
| 한 스텝 앞 행동 오차 | 평균 4.31 mrad (최대 43.89 mrad) |
| 정책 파일 | `models/bc_policy.npz` (1.6 MB) |

관측과 행동을 각각 표준화한 뒤, 시드만 다르게 준 MLP 다섯 개를 따로 학습해 추론할 때 평균을 씁니다. 표준편차가 0에 가까운 특징은 하한(0.01)을 두어 정규화가 값을 부풀리지 않게 막습니다. 앙상블 평균은 한 모델의 흔들림을 눌러 주어, 폐루프 실행에서 큐브를 놓치는 파지(Pick)가 눈에 띄게 줄어듭니다.

정책 파일에는 가중치와 정규화 통계, 트레이 기준 위치, 청크·실행 길이, 학습에 쓴 데이터셋 이름이 함께 담깁니다. 그래서 `eval_bc_policy.py`는 `scikit-learn` 없이 넘파이만으로 같은 예측을 다시 만듭니다.

### 평가

```bash
python scripts/eval_bc_policy.py
```

고정 자리 5회와 무작위 자리 20회를 돌려 자동 성공 판정으로 성공을 셉니다.

| 조건 | 성공 | 평균 스텝 | 트레이 오차 |
| --- | --- | --- | --- |
| 고정 자리 (0.210, 0.000) | 5/5 | 84.0 | 12.07 mm |
| 무작위 자리 20곳 | 20/20 | 78.4 | 6.88 mm |
| 전체 | 25/25 | 79.5 | 7.92 mm (최대 18.93 mm) |

에피소드는 69–86스텝 만에 끝났고, 시연 하나가 83–115프레임인 것과 비슷한 길이입니다. 성공한 에피소드의 장면은 `docs/eval_bc_success.png`에 남고, 회차마다의 판정 값은 `models/bc_policy_eval.json`에 쌓입니다.

### 청크를 나눠 실행하는 이유

정책이 매 스텝 관측을 다시 읽고 다음 목표를 예측하면, 측정값이 조금만 어긋나도 다음 예측이 그 어긋남을 따라가면서 오차가 커집니다. 시연에는 "조금 벗어난 상태에서 돌아오는" 장면이 없기 때문에, 벗어난 상태에서 부른 예측은 궤적을 되돌리지 않고 그대로 밀고 나가는 쪽으로 나옵니다. 그래서 8스텝씩 실행하던 설정에서는 25회 중 23회만 성공했고, 5스텝마다 관측으로 되돌아오게 바꾸자 25회 모두 성공했습니다. 실행 길이를 줄이면 같은 거리를 더 자주 확인하는 대신 예측 호출이 늘어납니다.

### 색 분할의 조건

파란 큐브와 초록 트레이를 찾는 HSV 범위는 이 장면의 조명과 재질을 기준으로 잡았습니다(`il_mujoco/bc_policy.py`의 `BLUE_HSV_LOW`·`GREEN_HSV_LOW`). 조명이나 배경색이 바뀌면 이 범위를 다시 잡아야 하고, 그 뒤에는 `train_bc_policy.py`부터 다시 돌리면 됩니다.

## 10. 공식 CLI로 실물·GPU로 넓히기

시뮬레이션 과제는 위 세 스크립트로 학습과 평가를 끝까지 돌립니다. 같은 과제를 실물 OMX로 옮기거나, ACT처럼 영상을 그대로 먹는 큰 정책으로 넓히거나, GPU에서 오래 학습할 때는 LeRobot의 공식 CLI를 씁니다. `configs/`에 명령을 그대로 옮겨 두었습니다.

| 파일 | 명령 | 하는 일 |
| --- | --- | --- |
| `configs/calibrate_omx.yaml` | `lerobot-calibrate` | 팔을 다시 조립했을 때 관절 영점을 다시 잡음<br>OMX는 출고 시 맞춰져 있어 보통은 필요 없음 |
| `configs/teleoperate_omx.yaml` | `lerobot-teleoperate` | 리더 암의 움직임을 팔로워가 따라감<br>카메라 두 대를 함께 보며 조작 |
| `configs/record_omx.yaml` | `lerobot-record` | 한 과제를 50회 시연해 데이터셋으로 저장 |
| `configs/train_act.yaml` | `lerobot-train` | `--policy.type=act`로 ACT 정책 학습 |
| `configs/eval_lerobot.yaml` | `lerobot-eval` | 등록된 시뮬레이터 벤치마크에서 성공률 집계 |
| `configs/rollout_omx.yaml` | `lerobot-rollout` | 학습한 정책으로 실물 팔을 스스로 움직임 |
| `configs/udev/99-omx.rules` | udev | 암과 카메라의 장치 이름을 고정 |

녹화는 아래 형태입니다. 카메라 이름을 `global`, `wrist`로 두면 이 저장소의 데이터셋 피처 이름과 그대로 맞습니다.

```bash
lerobot-record \
  --robot.type=omx_follower \
  --robot.port=/dev/omx_follower \
  --robot.id=omx_follower_arm \
  --robot.cameras="{global: {type: opencv, index_or_path: /dev/omx_cam_global, width: 320, height: 240, fps: 30}, wrist: {type: opencv, index_or_path: /dev/omx_cam_wrist, width: 320, height: 240, fps: 30}}" \
  --teleop.type=omx_leader \
  --teleop.port=/dev/omx_leader \
  --teleop.id=omx_leader_arm \
  --dataset.repo_id=excelh4/omx_cube_pick_place \
  --dataset.num_episodes=50 \
  --dataset.single_task=파란 큐브를 집어 초록 트레이에 놓는다 \
  --dataset.fps=10 \
  --dataset.push_to_hub=false \
  --display_data=true
```

학습은 데이터셋에 저장된 관절 수와 카메라 이름을 보고 입력 차원을 스스로 맞춥니다.

```bash
lerobot-train \
  --dataset.repo_id=excelh4/omx_cube_pick_place \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/act_omx_cube \
  --job_name=act_omx_cube \
  --steps=30000
```

학습한 정책을 실물에서 돌릴 때는 `lerobot-rollout`에 같은 로봇 설정과 정책 경로를 넘깁니다.

```bash
lerobot-rollout \
  --policy.path=outputs/train/act_omx_cube/checkpoints/last/pretrained_model \
  --robot.type=omx_follower \
  --robot.port=/dev/omx_follower \
  --robot.id=omx_follower_arm \
  --task=파란 큐브를 집어 초록 트레이에 놓는다 \
  --duration=120
```

OMX는 출고할 때 모터 id와 통신 설정, 관절 영점이 이미 맞춰져 있어서 캘리브레이션 없이 텔레옵을 시작할 수 있습니다(공식 OMX 문서). 팔을 분해해 다시 조립했거나 다른 기구를 붙였을 때만 `lerobot-calibrate`로 영점을 다시 잡습니다. udev 규칙으로 `/dev/omx_follower`, `/dev/omx_leader` 이름을 고정해 두면 포트 번호가 바뀌어도 명령을 그대로 쓸 수 있습니다.

### 실물로 옮길 때 준비하는 것

리더와 팔로워의 관절값은 `il_mujoco/teleop.py`의 `JointMapping`과 같은 규칙으로 맞춥니다. 리더 값에 부호와 배율, 오프셋을 곱해 팔로워 목표각으로 바꾸는 단순한 선형 매핑이고, 조립 방향이 반대인 축은 부호를 뒤집습니다. `lerobot-teleoperate`는 이 일을 내부에서 처리하므로, 직접 리더를 붙여 볼 때만 이 클래스를 씁니다.

장치 이름은 udev 규칙으로 고정합니다. 암 두 대는 USB 일련번호로 구분하고, 같은 모델의 카메라 두 대는 일련번호가 겹치기 때문에 꽂힌 USB 포트 경로로 구분합니다(`configs/udev/99-omx.rules`). 카메라 이름은 `global`, `wrist`로 두어야 데이터셋 피처 이름과 맞습니다.

처음 움직일 때는 팔 주변을 비우고, 손이 닿는 범위 안에 사람이 없는지 확인한 뒤, 비상 정지 방법(전원 차단 위치)을 먼저 정해 둡니다. 리더를 놓았을 때 팔로워가 어디로 갈지 모르는 상태에서 시작하지 않도록, 대기 자세를 정하고 그 자세에서 텔레옵을 시작하는 편이 안전합니다. 녹화는 짧은 에피소드 몇 개로 카메라 화면과 관절값이 함께 기록되는지 확인한 다음 횟수를 늘립니다.

## 11. 실행 순서

파이썬 3.10 이상과 `mujoco` 3.2 이상이면 시뮬레이션은 바로 돌아갑니다. 화면이 없는 서버에서는 오프스크린 렌더링을 위해 EGL을 쓰는데, `il_mujoco/env.py`가 `DISPLAY`가 없고 `MUJOCO_GL`이 비어 있을 때만 스스로 `egl`로 잡아 두므로, 다른 방식을 쓰려면 실행 전에 `MUJOCO_GL`을 직접 지정하면 됩니다.

```bash
# 1) 의존성 설치 (시뮬레이션과 학습까지)
pip install -e .
pip install -e ".[dev]"        # 시험까지 돌릴 때

# 2) 장면과 과제 확인
python scripts/check_imitation_physics.py

# 3) 정적 점검과 단위 시험
python scripts/verify_workspace.py
python -m unittest discover -s tests -v

# 4) 시연 데이터셋 생성 (이미 있으면 건너뛴다)
python scripts/generate_ik_demos.py --fixed-cube
python scripts/generate_ik_demos.py --random-cube

# 5) 정책 학습과 폐루프 평가
python scripts/train_bc_policy.py
python scripts/eval_bc_policy.py

# 6) 실물로 이어 갈 때는 LeRobot을 함께 설치
pip install -e ".[lerobot]"
```

`check_imitation_physics.py`는 `docs/`에 미리보기 이미지와 진행 장면 띠그림을 남깁니다. 데이터셋 생성은 영상을 함께 기록하는 쪽이 기본이고, `--no-render`를 붙이면 관절값만 기록합니다. 그림자 패스를 켜면 프레임마다 드는 비용이 커지므로 기본은 끄고, `--with-shadows`로 켤 수 있습니다.

학습은 표본과 앙상블 크기를 인자로 바꿀 수 있습니다. `--ensemble`을 늘리면 성공률이 조금 더 안정되고, `--epochs`·`--hidden`으로 모델 크기를 조절합니다. 평가는 `--fixed`·`--random`으로 회차를, `--seed`로 큐브 배치를 바꿉니다.

```bash
python scripts/train_bc_policy.py --dataset data/omx_cube_pick_place_fixed_5 --out models/bc_policy_fixed.npz
python scripts/eval_bc_policy.py --policy models/bc_policy_fixed.npz --random 20 --seed 11
```

## 12. 시험

| 파일 | 확인하는 것 |
| --- | --- |
| `tests/test_ik.py` | 쿼터니언 왕복, 파지 자세 회전행렬의 직교성과 방향, 회전벡터, 다섯 지점 수렴, 관절 한계, 닿지 않는 목표의 잔차, 계획 구성 |
| `tests/test_env.py` | 관측 모양과 dtype, 리셋 반복성, 스텝에 따른 관절 변화, 행동 잘라내기, 그리퍼 벌어짐, 큐브 배치 범위 |
| `tests/test_success.py` | 시작 상태는 실패, 트레이 안착 시 성공, 트레이 밖·공중·쥔 채 끝내기는 각각 실패 |
| `tests/test_dataset_schema.py` | 폴더 구조, `info.json`·`stats.json` 값, Parquet 컬럼, 에피소드 경계와 영상 구간 시각, 검수 통과, 잘못된 차원 거부 |
| `tests/test_bc_policy.py` | 색 분할 특징과 관측 16차원, 정책 저장·불러오기와 추론, 합성 표본 학습, 학습한 정책으로 실제 1회 성공, 데이터셋에서 표본 만들기 |

`scripts/verify_workspace.py`는 여기에 더해 금지 표현(업체명, 날짜, 요일, 기간 표기, 메타 표현)이 섞여 들어가지 않았는지, `configs/`의 명령에 쓰인 플래그가 공식 문서에서 확인한 목록 안에 있는지까지 봅니다. 플래그마다 근거 문서 주소를 함께 들고 있어서, 문서에 없는 이름이 들어오면 그 자리에서 걸립니다.

## 13. 범위와 확장

- 이 저장소의 정책은 5축 팔과 책상 위 320×240 두 카메라, 파란 큐브와 초록 트레이라는 조건에 맞춰 학습했습니다. 다른 로봇이나 다른 물체로 옮길 때는 `lerobot-record`로 그 조건의 시연을 모아 같은 파이프라인(`load_training_set` → `train_action_chunk_policy` → `run_episode`)으로 다시 학습합니다.
- 시연은 역기구학 스크립트로 만들어 사람의 손떨림과 속도 변화가 없습니다. 사람이 리더로 모은 데이터는 같은 과제라도 분포가 다르므로, 그 데이터로 학습할 때는 앙상블 크기와 청크·실행 길이를 다시 맞추는 편이 좋습니다.
- 관절이 다섯 개라 임의의 6차원 자세에는 도달하지 못합니다. 이 과제의 파지 자세처럼 다섯 축으로 표현되는 목표만 정확히 맞습니다.
- 정책은 청크 10스텝 중 5스텝을 실행하고 다시 예측합니다. 이 값을 늘리면 예측 호출이 줄지만 측정 오차가 쌓이고, 줄이면 추종이 촘촘해지는 대신 호출이 늘어납니다. 지금 설정은 두 경우를 모두 재 보고 고른 값입니다.
- 영상은 색 분할로 줄여 쓰기 때문에 조명이 크게 바뀌면 특징이 흔들립니다. 그때는 HSV 범위를 다시 잡고 학습을 다시 돌립니다.

## 14. 공식 문서 출처

- LeRobot 설치와 CLI: <https://huggingface.co/docs/lerobot/installation>
- LeRobot 모방학습(텔레옵·녹화·학습·실행): <https://huggingface.co/docs/lerobot/il_robots>
- LeRobotDataset v3.0 규격: <https://huggingface.co/docs/lerobot/lerobot-dataset-v3>
- OMX 하드웨어와 udev 규칙: <https://huggingface.co/docs/lerobot/omx>
- SO-101 캘리브레이션과 모터 설정: <https://huggingface.co/docs/lerobot/so101>
- 시뮬레이터 평가와 서버: <https://huggingface.co/docs/lerobot/simulation>
- 시뮬레이터 벤치마크 등록: <https://huggingface.co/docs/lerobot/adding_benchmarks>
- MuJoCo XML 참조: <https://mujoco.readthedocs.io/en/stable/XMLreference.html>
- MuJoCo 파이썬 바인딩: <https://mujoco.readthedocs.io/en/stable/python.html>
# lerobot-mujoco-omx
