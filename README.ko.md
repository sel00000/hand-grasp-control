# hand-grasp-control

사람 손 모양 로봇 손이 물체를 집어 들고, 옮기고, 내려놓게 하는 제어 구조다. 최근 논문 네 편과 GRIT 코드를 참고해
아키텍처와 상세 설계를 만들고, 그 설계를 파이썬으로 구현해 MuJoCo 4.0.1에서 시험했다.
**모든 결과는 시뮬레이션에서만 얻었다. 실물 손으로는 아직 돌리지 않았다.**

[English README](README.md) · 설계 문서는 영어로만 올렸다(`docs/`).

![잡아 옮기기 제어 구조](docs/figures/architecture.ko.png)

## 성공한 과제 전체 영상

물체를 집어 목표에 놓은 12편, 동전을 공중에서 두 바퀴 뒤집은 2편, 물체를 다시 집어 운반을 마친 2편을 **4분 12초** GIF 하나로 이어 붙였다. 각 시연은 첫 장면부터 마지막 장면까지 재생된다. README에서는 같은 길이의 경량 GIF가 재생된다. 동전 두 장면은 원본 슬로모션이다.

<p align="center"><a href="media/success/full-tasks.gif?raw=1"><img src="media/success/full-tasks-inline.gif" width="540" alt="생활 물체, 기본 도형, 작은 물체를 옮기고 동전을 튕긴 뒤 두 가지 운반 복구를 시연하는 연속 GIF"></a></p>

[모든 프레임이 담긴 연속 GIF](media/success/full-tasks.gif?raw=1) · [원하는 장면으로 이동하기 (MP4)](media/success/full-tasks.mp4) · [재료별 결과와 그래프](#생활-물체-pick-and-place)

| 시작 | 과제 | 개별 전체 GIF |
|---|---|---|
| 0:00 | 생활 물체 · 강체 | [세운 AA 건전지](media/household/rigid/aa-battery-upright.gif) |
| 0:14.80 | 생활 물체 · 유연체 | [스펀지](media/household/deformable/sponge.gif) · [휴지 뭉치](media/household/deformable/tissue-wad-success-3007.gif) |
| 1:11.12 | 기본 도형 | [상자](media/success/shapes/pick-place-box.gif) · [원통](media/success/shapes/pick-place-cylinder.gif) · [공](media/success/shapes/pick-place-sphere.gif) |
| 1:51.92 | 작거나 깨지기 쉬운 물체 | [전구](media/success/small-objects/grasp-bulb.gif) · [달걀](media/success/small-objects/grasp-egg.gif) · [포도](media/success/small-objects/grape-success-3005.gif) · [딸기](media/success/small-objects/grasp-strawberry.gif) |
| 2:49.96 | 받침 위 젓가락 | [둥근 젓가락](media/success/small-objects/grasp-chopstick-round.gif) · [각진 젓가락](media/success/small-objects/grasp-chopstick-square.gif) |
| 3:18.84 | 손 안 조작 | [동전 튕기기 · 83 mm](media/success/in-hand/coin-flip.gif) · [엄지 15 rad/s 제한 · 86 mm](media/success/in-hand/coin-flip-speed-limited.gif) |
| 3:29.64 | 복구 후 운반 | [이동한 물체 다시 집기](media/success/scenarios/scenario-moved-before-grasp.gif) · [운반 중 낙하 후 다시 집기](media/success/scenarios/scenario-lost-in-carry.gif) |

세운 건전지와 스펀지는 식탁 시험에서 각각 60/60회, 휴지 뭉치는 2/60회 목표에 놓았다. 영상에 나온 휴지 뭉치와 포도는 성공했던 시드로 다시 녹화했다.

<details>
<summary>휴지 뭉치와 포도 성공 시도의 그래프·원본·판정</summary>

| 물체 | 시드 | 설정 마찰계수 | 시연 기록 |
|---|---:|---:|---|
| 휴지 뭉치 | 3007 | 0.7 | [운반 중 낙하 0회](results/episodes/household/deformable/tissue-wad-success-3007/trial.json) · [시간 그래프](docs/figures/timelines/household/deformable/tissue-wad-success-3007.png) · [원본 MP4](media/success/originals/tissue-3007.mp4) |
| 포도 | 3005 | 1.0 | [운반 중 낙하 0회](results/episodes/grasp-grape-success-3005/trial.json) · [시간 그래프](docs/figures/timelines/grasp-grape-success-3005.png) · [원본 MP4](media/success/originals/grape-3005.mp4) |

</details>

<details>
<summary>정상·복구·보호 정지 시나리오 11개 전체 GIF와 판정</summary>

각 시나리오는 표에 적은 동작을 수행하면 통과한다.

| 시나리오 전체 GIF | 기록에서 확인한 동작 |
|---|---|
| [정상 운반](media/success/shapes/pick-place-box.gif) | [상자를 목표에 놓음](results/episodes/scenario-nominal/scenario.json) |
| [이동한 물체 다시 집기](media/success/scenarios/scenario-moved-before-grasp.gif) | [첫 시도가 빗나간 뒤 물체를 다시 찾아 놓음](results/episodes/scenario-moved-before-grasp/scenario.json) |
| [운반 중 낙하 후 다시 집기](media/success/scenarios/scenario-lost-in-carry.gif) | [낙하를 감지하고 물러난 뒤 다시 집어 놓음](results/episodes/scenario-lost-in-carry/scenario.json) |
| [인식 실패](media/success/scenarios/scenario-bad-perception.gif) | [손을 움직이기 전에 정지](results/episodes/scenario-bad-perception/scenario.json) |
| [잡기 전 과열](media/success/scenarios/scenario-hot-before-grasp.gif) | [물체에 닿기 전에 정지](results/episodes/scenario-hot-before-grasp/scenario.json) |
| [빈손 파지](media/success/scenarios/scenario-empty-grasp.gif) | [빈손을 확인하고 재시도한 뒤 손을 편 채 정지](results/episodes/scenario-empty-grasp/scenario.json) |
| [중량 초과](media/success/scenarios/scenario-heavy.gif) | [물체를 식탁 위에 둔 채 정지](results/episodes/scenario-heavy/scenario.json) |
| [명령 중단](media/success/scenarios/scenario-policy-dies.gif) | [명령이 끊긴 것을 감지하고 정지](results/episodes/scenario-policy-dies/scenario.json) |
| [운반 중 과열](media/success/scenarios/scenario-thermal-in-carry.gif) | [물체를 식탁에 내려놓고 손을 폄](results/episodes/scenario-thermal-in-carry/scenario.json) |
| [놓을 곳에 받침 없음](media/success/scenarios/scenario-no-support.gif) | [물체를 계속 쥐고 작업자를 호출](results/episodes/scenario-no-support/scenario.json) |
| [장치 고장](media/success/scenarios/scenario-device-fault.gif) | [비상 정지로 팔을 멈추고 작업자를 호출](results/episodes/scenario-device-fault/scenario.json) |

</details>

눕힌 건전지, 페트병 뚜껑, 충전 케이블, 감자칩은 집어 옮겨 놓기 전 과정을 통과한 시도가 0회였다. 공 두 개의 연속 굴리기와 연필 한 바퀴 돌리기의 측정값도 아래에 있다. [생활 물체 벤치마크](results/household/README.md) · [손 안 조작 결과](#손-안-조작손바닥을-위로)

> **손에 대하여.** 이 프로젝트의 손은 Wuji Hand 2.2를 참고해 우리가 만든 사람 손 모양의 로봇 손이다. 우리 손의
> 모델이 완성될 때까지 시뮬레이션과 인터페이스는 임시로 Wuji Hand 2.2 형식(왼손의 관절 배치 20개, 구동기 한계,
> 제조사 시뮬레이션 모델)을 따른다. 이 저장소에서 Wuji라고 적은 곳은 그 참고 손과 그 문서를 가리킨다.

## 무엇이 들어 있나

- [성공한 과제 전체 영상](#성공한-과제-전체-영상)
- [생활 물체 Pick-and-place 결과와 재료별 전체 GIF](#생활-물체-pick-and-place)

- **설계 문서**(영어): [아키텍처](docs/architecture.md), [상세 설계](docs/design.md)(단계 순서, 힘 조절, 의사코드,
  검토 이력, 구현하며 바뀐 것), [파이프라인](docs/pipeline.md)(학습, 보정, 데이터, 평가, 이정표),
  [참고자료와 근거](docs/references.md), [추가 과제 결과](docs/extra-tasks.md).
- **구현**(`handctl/`): 복구와 안전 정지를 갖춘 11단계 순서 관리, 항상 켜진 힘 상한을 가진 손가락별 힘 조절,
  스크립트 지휘, 쥐는 자세 계열 세 가지를 쓰는 규칙 기반 계획, 관절 임피던스 손 구동과 팔 대신 손목 자세 서보를
  쓰는 MuJoCo 구현, 시뮬레이션 인식, 평가 도구, 손 안 조작 실험.
- **시험** 193개(`tests/`).
- **근거 자료**: 결과 기록(`results/`, 녹화한 에피소드마다의 기록은 `results/episodes/`), 그래프(`docs/graphs/`,
  `docs/graphs/src/make_graphs.py`가 `results/`의 기록으로 다시 그린다), 장면 모음(`docs/figures/sheets/`), 녹화한
  잡아 옮기기 에피소드마다의 진행 그래프(`docs/figures/timelines/`), 영상 29개(`media/videos/`), 영상을 모두 첨부한
  보고서(영어 [PDF](docs/report/report.en.pdf), 한국어 [PDF](docs/report/report.ko.pdf)).

## 결과

### 기본 도형 세 가지 잡아 옮기기

![기본 도형](docs/graphs/basic-shapes.ko.png)

보통 힘 등급, 도형마다 20회. 시도마다 물체 위치 ±15 mm, 상자 방향 ±0.4 rad, 질량 ±20 %, 손끝–물체 마찰
0.6–1.0을 무작위로 바꿨다.

| 조건 | 상자 45 mm | 원통 지름 45 mm | 공 지름 55 mm | 합 |
|---|---|---|---|---|
| 일반 | 20 / 20 | 17 / 20 | 20 / 20 | **57 / 60** |
| 거친 조건(강성 +25 %, 관절 마찰 −30 %, 중력 모형 85 %, 센서·인식 잡음, 시각 질문 30 % 무응답) | 20 / 20 | 19 / 20 | 16 / 20 | **55 / 60** |

물체가 놓을 자리 3 cm 안에 있고, 옮기는 동안 떨어지지 않았고, 공중에서 놓지 않고 내려놓았을 때만 성공으로 센다.
일반 조건 성공 57회 가운데 4회는 들거나 옮기다 한 번 떨어뜨린 뒤 다시 집은 것이다. 두 조건의 실패
8회 가운데 7회가 마찰 0.76 이하였다.

**정정.** 처음에는 60 / 60과 57 / 60으로 보고했다. 그때는 모든 시도에서 손끝–물체 마찰이 1.0이었다. MuJoCo는 닿은
두 물체의 마찰 중 큰 쪽을 쓰는데 손끝이 1.0이어서, 무작위로 바꾼 마찰이 접촉에 적용되지 않았다. 위 숫자는 마찰을
실제로 적용하고 성공 기준을 엄격하게 한 뒤 다시 잰 값이다.

![힘 등급별 손가락 힘](docs/graphs/force-classes.ko.png)

| 힘 등급 | 손가락당 목표 | 옮기는 동안 잰 손가락당 힘 (평균, 범위) | 완료 |
|---|---|---|---|
| 약하게 | 0.5 N | 0.45 N (0.41–0.49) | 18 / 18 |
| 보통 | 1.0 N | 0.73 N (0.44–0.92) | 57 / 60 |
| 강하게(2.5배 무거운 물체) | 무게로 계산, 보통 이상 | 0.88 N (0.73–1.32) | 15 / 18 |

**고장 상황 시나리오**: 11개 중 11개가 설계대로 끝났다(물체를 옮기거나 빼앗음, 너무 무거움, 쥐기 전과
옮기는 중 과열, 지휘 명령 끊김, 놓을 자리에 받침 없음, 장치 고장, 촬영 실패). [영상](#영상) 참고.

### 깨지기 쉬운 물체와 작은 물체

![마찰별 성공 횟수](docs/graphs/small-objects-friction.ko.png)

약한 힘 등급, 칸마다 10회. 숫자는 **한 번도 떨어뜨리지 않은** 횟수이고, "(+n)"은 옮기다 한 번 떨어뜨린 뒤 다시
집어 끝낸 횟수다.

| 물체 | 마찰 0.5 | 마찰 0.7 | 마찰 1.0 | 손끝 하나가 준 가장 큰 힘 |
|---|---|---|---|---|
| 전구(유리구 지름 60 mm) | 8 / 10 | 10 / 10 | 10 / 10 | 2.5 N |
| 달걀(57 × 43 mm) | 2 / 10 | 10 / 10 | 10 / 10 | 2.2 N |
| 포도(지름 22 mm) | 0 / 10 | 0 / 10 | 1 / 10 (+8) | 1.3 N |
| 딸기(38 × 30 mm) | 1 / 10 | 10 / 10 | 10 / 10 | 1.6 N |
| 둥근 젓가락(지름 6 mm), 받침 위 | 10 / 10 | 10 / 10 | 10 / 10 | 1.4 N |
| 각진 젓가락(7 mm), 받침 위 | 10 / 10 | 10 / 10 | 10 / 10 | 1.6 N |

- 손끝 마찰이 0.7 이상이면 전구, 달걀, 딸기, 받침 위 젓가락은 약한 힘으로 10회 모두 옮긴다. 0.5에서는 달걀과 딸기를
  대부분 놓친다(10회 중 2회, 1회 성공. 전구는 8회). 실물 손끝의 마찰은 아직 모른다.
- 포도는 위에서 내려와 집는 이 방식으로는 어렵다. 식탁 위에서는 손끝이 포도의 가장 넓은 곳 아래로 들어가지 못한다.
- 식탁에 바로 놓인 젓가락은 손이 움직이기 전에 "쥘 수 없음"으로 거절한다(10회 중 10회).
- 세게 쥔다고 나아지지 않는다. 가장 넓은 곳보다 위를 누르는 접촉은 힘이 셀수록 물체를 더 밀어낸다.
- 달걀은 두 판 사이에서 38–57 N에 깨진다(Křivánek 외 2016). 달걀에 손끝 하나가 준 가장 큰 힘은 2.2 N이었다.
  시뮬레이션에서 물체는 강체여서 멍은 계산하지 않는다.

![손끝 힘과 손상 한계](docs/graphs/forces-vs-limits.ko.png)

![달걀을 한 번 잡아 옮기는 과정](docs/graphs/egg-timeline.ko.png)

| | | |
|---|---|---|
| ![달걀](media/previews/grasp-egg.gif) | ![젓가락](media/previews/grasp-chopstick-round.gif) | ![상자](media/previews/pick-place-box.gif) |

자세한 결과, 실패한 까닭, 시험하며 찾아 고친 측정 결함은 [docs/extra-tasks.md](docs/extra-tasks.md)(영어)에 있다.

### 손 안 조작(손바닥을 위로)

잡아 옮기기 설계의 범위 밖이라, 손가락 동작을 시뮬레이션에서 탐색해 찾았다.

| 과제 | 결과 |
|---|---|
| 엄지로 동전 튕기기 | 83 mm 올라가며 2바퀴 뒤집힘(엄지 최고 20 rad/s). 시작 위치를 최대 1.5 mm 옮기고 동전 마찰을 0.3–0.8로 바꾸면 21회 중 9회. 엄지를 15 rad/s로 제한하면 86 mm, 2바퀴, 21회 중 3회. 받아 내지는 못함 |
| 공 두 개 굴리기 | 정해진 동작: 한 시작 조건에서 20초에 499°(공이 튀어 오름), 시작을 3 mm 옮기면 10회 중 0회. 피드백 제어(공 위치를 읽는 표본 기반 예측 제어): 던지지 않고 굴리지만 151°에서 멈춤, 흔든 20회 중 최대 339°, 한 바퀴는 0회 |
| 연필 돌리기 | 손바닥 위: 60초 동안 36° 돌고 멈춤. 엄지와 손가락 사이에서 굴리기: 한 번에 약 140°(양쪽이 함께 닿은 동안은 31–47°) 구른 뒤 튕겨 나감 |

| | | |
|---|---|---|
| ![동전](media/previews/coin-flip.gif) | ![공 두 개](media/previews/baoding-feedback-mpc.gif) | ![연필](docs/graphs/pencil-rotation.ko.png) |

![동전](docs/graphs/coin-flip-robustness.ko.png)
![공 두 개](docs/graphs/baoding-rotation.ko.png)

### 생활 물체 Pick-and-place

세워 둔 AA 건전지와 스펀지는 평평한 식탁에서 각각 **60/60회** 들어 옮겨 놓았다. 휴지 뭉치는 **59/60회** 들었고 목표에 놓기까지 성공한 시도는 **2/60회**였다.

Wuji Hand 2.2 왼손 모형으로 식탁 위 420회, 받침과 케이블 파지 위치를 바꾼 조건에서 40회를 추가로 시험했다. 식탁 시험은 물체·자세마다 두 힘 등급(GENTLE, FIRM)과 세 마찰계수(0.5, 0.7, 1.0)를 조합해 10회씩 실행했다.

Pick과 Pick-and-place의 분모는 전체 시행이다. Place의 분모는 목표에서 손을 펴기 시작한 시행이며, —는 그 단계에 도달한 시도가 없었다는 뜻이다.

| 재료군 | 식탁 위 물체·자세 | Pick | Place | Pick-and-place |
|---|---|---:|---:|---:|
| 강체 | AA 건전지 · 세움 | 60/60 | 60/60 | **60/60** |
| 강체 | AA 건전지 · 눕힘 | 0/60 | — | **0/60** |
| 강체 | 페트병 뚜껑 | 0/60 | — | **0/60** |
| 유연체 | 스펀지 | 60/60 | 60/60 | **60/60** |
| 유연체 | 휴지 뭉치 | 59/60 | 2/26 | **2/60** |
| 케이블 하네스 | 충전 케이블 · 선 중앙 | 0/60 | — | **0/60** |
| 취성물 | 감자칩 | 0/60 | — | **0/60** |

![힘·마찰 조건별 Pick, Place 및 전체 운반 성공 횟수](docs/graphs/household/pick-place.ko.png)

[재료군별 CSV](results/household/materials.csv) · [조건별 CSV](results/household/conditions.csv) · [원자료와 판정 기준](results/household/README.md)

아래 GIF는 모두 GENTLE, 설정 마찰계수 0.7, 시드 3000의 **전체 녹화**다. 누르면 원본 크기(640 × 480)로 열린다. 0.56초 영상은 계획 단계에서 멈춘 뒤 장면이 안정될 때까지의 기록이다.

#### 강체

눕힌 건전지는 손이 움직이기 전에 계획이 종료됐다. 뚜껑은 60회 모두 손끝이 닿았지만 시험 들기를 통과하지 못했다.

<table>
<tr>
<td width="33%" valign="top"><strong>AA 건전지 · 세움</strong><br><a href="media/household/rigid/aa-battery-upright.gif"><img src="media/household/rigid/aa-battery-upright.gif" width="100%" alt="AA 건전지 · 세움"></a><br>목표에 내려놓음<br><a href="media/household/rigid/aa-battery-upright.gif">전체 GIF (14.80초)</a> · <a href="docs/figures/timelines/household/rigid/aa-battery-upright.png">시간 그래프</a></td>
<td width="33%" valign="top"><strong>AA 건전지 · 눕힘</strong><br><a href="media/household/rigid/aa-battery-lying.gif"><img src="media/household/rigid/aa-battery-lying.gif" width="100%" alt="AA 건전지 · 눕힘"></a><br>계획 단계에서 멈춤<br><a href="media/household/rigid/aa-battery-lying.gif">전체 GIF (0.56초)</a> · <a href="docs/figures/timelines/household/rigid/aa-battery-lying.png">시간 그래프</a></td>
<td width="33%" valign="top"><strong>페트병 뚜껑</strong><br><a href="media/household/rigid/bottle-cap.gif"><img src="media/household/rigid/bottle-cap.gif" width="100%" alt="페트병 뚜껑"></a><br>손끝 접촉 후 시험 들기 실패<br><a href="media/household/rigid/bottle-cap.gif">전체 GIF (9.92초)</a> · <a href="docs/figures/timelines/household/rigid/bottle-cap.png">시간 그래프</a></td>
</tr>
</table>

#### 유연체

스펀지의 두 면이 안으로 눌린 최대 거리의 합은 약한 힘에서 8.69–8.94 mm, 보통 힘에서 12.69–13.46 mm였다. 시간 그래프의 마지막 패널에 눌림 거리가 표시된다.

<table>
<tr>
<td width="50%" valign="top"><strong>스펀지</strong><br><a href="media/household/deformable/sponge.gif"><img src="media/household/deformable/sponge.gif" width="100%" alt="스펀지"></a><br>눌린 상태로 옮겨 목표에 내려놓음<br><a href="media/household/deformable/sponge.gif">전체 GIF (14.32초)</a> · <a href="docs/figures/timelines/household/deformable/sponge.png">시간 그래프</a></td>
<td width="50%" valign="top"><strong>휴지 뭉치</strong><br><a href="media/household/deformable/tissue-wad.gif"><img src="media/household/deformable/tissue-wad.gif" width="100%" alt="휴지 뭉치"></a><br>들어 올린 뒤 받침을 확인하지 못해 정지<br><a href="media/household/deformable/tissue-wad.gif">전체 GIF (60.40초)</a> · <a href="docs/figures/timelines/household/deformable/tissue-wad.png">시간 그래프</a></td>
</tr>
</table>

#### 케이블 하네스

지름 4 mm인 선 중앙은 15 mm 받침에서도 0/10회였다. 커넥터를 노린 식탁 시험은 0/10회였다. 받침 위 커넥터는 10회 모두 손이 닿았고 대표 시도에서 112 mm 올라갔다. 운반 중 케이블 일부가 지지면에 닿아 케이블 전체를 들어 옮긴 횟수는 0/10회였다.

<table>
<tr>
<td width="50%" valign="top"><strong>충전 케이블 선 중앙 · 식탁</strong><br><a href="media/household/cable-harness/midspan-table.gif"><img src="media/household/cable-harness/midspan-table.gif" width="100%" alt="충전 케이블 선 중앙 · 식탁"></a><br>계획 단계에서 멈춤<br><a href="media/household/cable-harness/midspan-table.gif">전체 GIF (0.56초)</a> · <a href="docs/figures/timelines/household/cable-harness/midspan-table.png">시간 그래프</a></td>
<td width="50%" valign="top"><strong>충전 케이블 선 중앙 · 받침</strong><br><a href="media/household/cable-harness/midspan-rests.gif"><img src="media/household/cable-harness/midspan-rests.gif" width="100%" alt="충전 케이블 선 중앙 · 받침"></a><br>계획 단계에서 멈춤<br><a href="media/household/cable-harness/midspan-rests.gif">전체 GIF (0.56초)</a> · <a href="docs/figures/timelines/household/cable-harness/midspan-rests.png">시간 그래프</a></td>
</tr>
<tr>
<td width="50%" valign="top"><strong>충전 케이블 커넥터 · 식탁</strong><br><a href="media/household/cable-harness/connector-table.gif"><img src="media/household/cable-harness/connector-table.gif" width="100%" alt="충전 케이블 커넥터 · 식탁"></a><br>계획 단계에서 멈춤<br><a href="media/household/cable-harness/connector-table.gif">전체 GIF (0.56초)</a> · <a href="docs/figures/timelines/household/cable-harness/connector-table.png">시간 그래프</a></td>
<td width="50%" valign="top"><strong>충전 케이블 커넥터 · 받침</strong><br><a href="media/household/cable-harness/connector-rests.gif"><img src="media/household/cable-harness/connector-rests.gif" width="100%" alt="충전 케이블 커넥터 · 받침"></a><br>커넥터가 움직이는 동안 선 일부가 지지면에 닿음<br><a href="media/household/cable-harness/connector-rests.gif">전체 GIF (14.08초)</a> · <a href="docs/figures/timelines/household/cable-harness/connector-rests.png">시간 그래프</a></td>
</tr>
</table>

#### 취성물

15 mm 받침에서는 감자칩을 8/10회 들었고, 놓기를 시도한 1회는 목표에 내려놓았다. 그 시도에서 손 마디 하나가 가한 최대 힘은 1.227 N이었다. 10회 중 9회가 가정한 손상 하중 1 N을 넘었고 전체 성공은 0/10회였다. 실제 파손 강도는 미측정이다.

<table>
<tr>
<td width="50%" valign="top"><strong>감자칩 · 식탁</strong><br><a href="media/household/brittle/potato-chip-table.gif"><img src="media/household/brittle/potato-chip-table.gif" width="100%" alt="감자칩 · 식탁"></a><br>계획 단계에서 멈춤<br><a href="media/household/brittle/potato-chip-table.gif">전체 GIF (0.56초)</a> · <a href="docs/figures/timelines/household/brittle/potato-chip-table.png">시간 그래프</a></td>
<td width="50%" valign="top"><strong>감자칩 · 받침</strong><br><a href="media/household/brittle/potato-chip-rests.gif"><img src="media/household/brittle/potato-chip-rests.gif" width="100%" alt="감자칩 · 받침"></a><br>들어 올린 뒤 놓침. 가정한 손상 하중 초과<br><a href="media/household/brittle/potato-chip-rests.gif">전체 GIF (21.68초)</a> · <a href="docs/figures/timelines/household/brittle/potato-chip-rests.png">시간 그래프</a></td>
</tr>
</table>

![시도별 감자칩 손·받침 최대 하중](docs/graphs/household/chip-forces.ko.png)

## 영상

미리보기는 이 페이지에서 바로 재생된다. 누르면 원본 영상(MP4, 960×720)이 열린다.

**잡아 옮기기**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/pick-place-box.mp4"><img src="media/previews/pick-place-box.gif" width="100%" alt="pick-place-box"></a><br><sub>상자 45 mm, 보통 힘 등급: 집어 옮겨 내려놓기<br><a href="media/videos/pick-place-box.mp4">pick-place-box.mp4</a> · <a href="docs/figures/timelines/pick-place-box.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pick-place-cylinder.mp4"><img src="media/previews/pick-place-cylinder.gif" width="100%" alt="pick-place-cylinder"></a><br><sub>원통 지름 45 mm, 보통 힘 등급<br><a href="media/videos/pick-place-cylinder.mp4">pick-place-cylinder.mp4</a> · <a href="docs/figures/timelines/pick-place-cylinder.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pick-place-sphere.mp4"><img src="media/previews/pick-place-sphere.gif" width="100%" alt="pick-place-sphere"></a><br><sub>공 지름 55 mm, 약한 힘 등급<br><a href="media/videos/pick-place-sphere.mp4">pick-place-sphere.mp4</a> · <a href="docs/figures/timelines/pick-place-sphere.png">진행 그래프</a></sub></td>
</tr>
</table>

**고장 상황**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-nominal.mp4"><img src="media/previews/scenario-nominal.gif" width="100%" alt="scenario-nominal"></a><br><sub>고장 상황: 정상 실행<br><a href="media/videos/scenario-nominal.mp4">scenario-nominal.mp4</a> · <a href="docs/figures/timelines/scenario-nominal.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-empty-grasp.mp4"><img src="media/previews/scenario-empty-grasp.gif" width="100%" alt="scenario-empty-grasp"></a><br><sub>쥐기 직전에 물체를 치움: 빈손으로 닫음, 복구 1회, 정지<br><a href="media/videos/scenario-empty-grasp.mp4">scenario-empty-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-empty-grasp.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-moved-before-grasp.mp4"><img src="media/previews/scenario-moved-before-grasp.gif" width="100%" alt="scenario-moved-before-grasp"></a><br><sub>쥐기 직전에 물체를 옮김: 다시 보고 옮겨진 자리에서 집음<br><a href="media/videos/scenario-moved-before-grasp.mp4">scenario-moved-before-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-moved-before-grasp.png">진행 그래프</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-heavy.mp4"><img src="media/previews/scenario-heavy.gif" width="100%" alt="scenario-heavy"></a><br><sub>0.8 kg 상자: 잰 무게로 힘을 올려 봄, 내려놓고 옮기지 않음<br><a href="media/videos/scenario-heavy.mp4">scenario-heavy.mp4</a> · <a href="docs/figures/timelines/scenario-heavy.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-lost-in-carry.mp4"><img src="media/previews/scenario-lost-in-carry.gif" width="100%" alt="scenario-lost-in-carry"></a><br><sub>옮기는 중에 물체가 빠짐: 알아채고 손을 풀고 다시 집음<br><a href="media/videos/scenario-lost-in-carry.mp4">scenario-lost-in-carry.mp4</a> · <a href="docs/figures/timelines/scenario-lost-in-carry.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-thermal-in-carry.mp4"><img src="media/previews/scenario-thermal-in-carry.gif" width="100%" alt="scenario-thermal-in-carry"></a><br><sub>옮기는 중 관절 86 °C: 내려놓고 손을 풀고 정지<br><a href="media/videos/scenario-thermal-in-carry.mp4">scenario-thermal-in-carry.mp4</a> · <a href="docs/figures/timelines/scenario-thermal-in-carry.png">진행 그래프</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-hot-before-grasp.mp4"><img src="media/previews/scenario-hot-before-grasp.gif" width="100%" alt="scenario-hot-before-grasp"></a><br><sub>쥐기 전 81 °C: 쥐지 않고 정지<br><a href="media/videos/scenario-hot-before-grasp.mp4">scenario-hot-before-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-hot-before-grasp.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-policy-dies.mp4"><img src="media/previews/scenario-policy-dies.gif" width="100%" alt="scenario-policy-dies"></a><br><sub>다가가기 지휘가 명령을 끊음: 80 ms 뒤 목표 고정, 300 ms 뒤 안전 정지<br><a href="media/videos/scenario-policy-dies.mp4">scenario-policy-dies.mp4</a> · <a href="docs/figures/timelines/scenario-policy-dies.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-no-support.mp4"><img src="media/previews/scenario-no-support.gif" width="100%" alt="scenario-no-support"></a><br><sub>놓을 자리가 식탁 밖: 받침을 느끼지 못해 쥔 채 멈추고 사람을 부름<br><a href="media/videos/scenario-no-support.mp4">scenario-no-support.mp4</a> · <a href="docs/figures/timelines/scenario-no-support.png">진행 그래프</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-device-fault.mp4"><img src="media/previews/scenario-device-fault.gif" width="100%" alt="scenario-device-fault"></a><br><sub>옮기는 중 장치 고장: 비상 정지(모터가 꺼져 물체가 떨어짐)<br><a href="media/videos/scenario-device-fault.mp4">scenario-device-fault.mp4</a> · <a href="docs/figures/timelines/scenario-device-fault.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-bad-perception.mp4"><img src="media/previews/scenario-bad-perception.gif" width="100%" alt="scenario-bad-perception"></a><br><sub>촬영이 연달아 실패: 움직이지 않고 정지<br><a href="media/videos/scenario-bad-perception.mp4">scenario-bad-perception.mp4</a> · <a href="docs/figures/timelines/scenario-bad-perception.png">진행 그래프</a></sub></td>
<td width="33%"></td>
</tr>
</table>

**깨지기 쉬운 물체와 작은 물체**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/grasp-egg.mp4"><img src="media/previews/grasp-egg.gif" width="100%" alt="grasp-egg"></a><br><sub>달걀, 약한 힘 등급, 마찰 0.7<br><a href="media/videos/grasp-egg.mp4">grasp-egg.mp4</a> · <a href="docs/figures/timelines/grasp-egg.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-bulb.mp4"><img src="media/previews/grasp-bulb.gif" width="100%" alt="grasp-bulb"></a><br><sub>전구, 약한 힘 등급, 마찰 0.7<br><a href="media/videos/grasp-bulb.mp4">grasp-bulb.mp4</a> · <a href="docs/figures/timelines/grasp-bulb.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-strawberry.mp4"><img src="media/previews/grasp-strawberry.gif" width="100%" alt="grasp-strawberry"></a><br><sub>딸기, 약한 힘 등급, 마찰 0.7<br><a href="media/videos/grasp-strawberry.mp4">grasp-strawberry.mp4</a> · <a href="docs/figures/timelines/grasp-strawberry.png">진행 그래프</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/grasp-grape.mp4"><img src="media/previews/grasp-grape.gif" width="100%" alt="grasp-grape"></a><br><sub>포도, 약한 힘 등급, 마찰 1.0 (옮기다 한 번 떨어뜨리고 다시 집음)<br><a href="media/videos/grasp-grape.mp4">grasp-grape.mp4</a> · <a href="docs/figures/timelines/grasp-grape.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-chopstick-round.mp4"><img src="media/previews/grasp-chopstick-round.gif" width="100%" alt="grasp-chopstick-round"></a><br><sub>둥근 젓가락(지름 6 mm)을 받침에서 집어 다른 받침에 놓기<br><a href="media/videos/grasp-chopstick-round.mp4">grasp-chopstick-round.mp4</a> · <a href="docs/figures/timelines/grasp-chopstick-round.png">진행 그래프</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-chopstick-square.mp4"><img src="media/previews/grasp-chopstick-square.gif" width="100%" alt="grasp-chopstick-square"></a><br><sub>각진 젓가락(7 mm), 받침 위<br><a href="media/videos/grasp-chopstick-square.mp4">grasp-chopstick-square.mp4</a> · <a href="docs/figures/timelines/grasp-chopstick-square.png">진행 그래프</a></sub></td>
</tr>
</table>

**손 안 조작(손바닥을 위로)**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/coin-flip.mp4"><img src="media/previews/coin-flip.gif" width="100%" alt="coin-flip"></a><br><sub>엄지로 동전 튕기기: 83 mm 올라가며 두 바퀴 뒤집힘(느린 화면)<br><a href="media/videos/coin-flip.mp4">coin-flip.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/coin-flip-speed-limited.mp4"><img src="media/previews/coin-flip-speed-limited.gif" width="100%" alt="coin-flip-speed-limited"></a><br><sub>엄지 속도를 15 rad/s 이하로 제한하고 따로 찾은 동작: 86 mm 올라가며 2바퀴 뒤집힘<br><a href="media/videos/coin-flip-speed-limited.mp4">coin-flip-speed-limited.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/coin-flick-first-search.mp4"><img src="media/previews/coin-flick-first-search.gif" width="100%" alt="coin-flick-first-search"></a><br><sub>처음 찾은 동작: 239 mm 올라가지만 뒤집히지 않음(돌며 흔들림)<br><a href="media/videos/coin-flick-first-search.mp4">coin-flick-first-search.mp4</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/coin-flick-first-search-limited.mp4"><img src="media/previews/coin-flick-first-search-limited.gif" width="100%" alt="coin-flick-first-search-limited"></a><br><sub>처음 찾은 방식으로 엄지 속도를 제한해 따로 찾은 동작<br><a href="media/videos/coin-flick-first-search-limited.mp4">coin-flick-first-search-limited.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/baoding-open-loop.mp4"><img src="media/previews/baoding-open-loop.gif" width="100%" alt="baoding-open-loop"></a><br><sub>공 두 개, 정해진 동작: 한 시작 조건에서 499° (공이 튀어 오름)<br><a href="media/videos/baoding-open-loop.mp4">baoding-open-loop.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/baoding-open-loop-alternative.mp4"><img src="media/previews/baoding-open-loop-alternative.gif" width="100%" alt="baoding-open-loop-alternative"></a><br><sub>공 두 개, 다른 정해진 동작: 정확한 시작에서 301°, 시작을 옮긴 10회 중 1회는 두 공을 손에 둔 채 한 바퀴를 넘김(732°)<br><a href="media/videos/baoding-open-loop-alternative.mp4">baoding-open-loop-alternative.mp4</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/baoding-feedback-mpc.mp4"><img src="media/previews/baoding-feedback-mpc.gif" width="100%" alt="baoding-feedback-mpc"></a><br><sub>공 두 개, 피드백 제어: 던지지 않고 굴리지만 150° 근처에서 멈춤<br><a href="media/videos/baoding-feedback-mpc.mp4">baoding-feedback-mpc.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pencil-palm-spin.mp4"><img src="media/previews/pencil-palm-spin.gif" width="100%" alt="pencil-palm-spin"></a><br><sub>손바닥 위 연필: 36° 돌고 멈춤<br><a href="media/videos/pencil-palm-spin.mp4">pencil-palm-spin.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pencil-roll.mp4"><img src="media/previews/pencil-roll.gif" width="100%" alt="pencil-roll"></a><br><sub>엄지와 손가락 사이에서 연필 굴리기: 약 140° 뒤 튕겨 나감<br><a href="media/videos/pencil-roll.mp4">pencil-roll.mp4</a></sub></td>
</tr>
</table>


진행 그래프에는 단계, 손가락마다의 상태, 명령한 닫는 토크와 실제로 건 토크, 물체에 걸린 실제 접촉력, 팔이 느낀
무게의 추정이 시간에 따라 나온다(그래프의 글자는 영어). 에피소드의 기록은 `results/episodes/<영상 이름>/result.json`이다.

## 어떻게 동작하나

![단계](docs/figures/stages.ko.png)

- **순서 관리(25 Hz)**는 시계가 아니라 일이 일어나야 다음 단계로 넘어간다(쥐었음 확인, 시험 들기 통과, 받침에 닿음
  등). 실패하면 복구하고(들고 있을지 모르면 먼저 내려놓고, 손을 풀고, 물러나 다시 본다. 다시 쥐기 1번, 다시 계획
  2번) 안 되면 안전하게 멈춘다. 공중에서 손을 펴서 놓지 않는다(장치 고장으로 비상 정지하면 모터가 꺼져 물체가 떨어진다).
- **지휘(25 Hz)**는 손목과 손가락이 어디로 갈지 말한다. 지금은 스크립트이고, 학습한 쥐기 정책과 원격조작이 같은
  명령 형식으로 들어올 자리가 있다.
- **힘 조절(500 Hz)**은 얼마나 세게 쥘지 맡는다. 항상 켜진 힘 상한, 손가락마다의 상태기계(지켜보기 → 접촉 확인 →
  힘 유지 → 풀기), 힘 사다리가 있는 힘 유지, 옮기는 동안의 가속 보상. **감시**는 한계, 온도, 명령 끊김을 본다.
- **손 구동(1 kHz)**은 관절 임피던스 식 τ = Kp(q_d − q) + Kd(q̇_d − q̇) + τ_ff를 토크 상한 안에서 계산한다.
- **계획**은 쥐는 자세 계열(세 손가락 집기, 네 손가락 감싸 집기, 손끝 집기), 다가가는 방향, 힘 등급, 놓을 자리를
  정한다. 지금은 규칙 기반이다.

## 파이프라인

![파이프라인](docs/figures/pipeline.ko.png)

실물 손의 보정 값은 시뮬레이션(구동 모델, 무작위화 범위)과 실행(힘 모델, 문턱, 한계) 양쪽에 들어간다. 학습한 쥐기
정책과 모방학습 지휘자는 시뮬레이션 학습과 원격조작에서 나온다. 하드웨어 단계 사이마다 평가 관문을 둔다. 이정표
M0(설계)과 M1(스크립트로 닫는 시뮬레이션)을 마쳤고 M2–M6은 계획 단계다.

## 실행

### 결과를 얻은 환경

| 소프트웨어 | 버전 |
|---|---|
| Python | 3.12.16 |
| MuJoCo | 4.0.1 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| PyYAML | 6.0.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| pytest | 9.2.0 |

Ubuntu 26.04.1 LTS(WSL2, Windows), Intel Core i5-13400, 메모리 16 GB. 시뮬레이션: 시간 간격 1 ms(물리와 손 구동
1 kHz), implicit-fast 적분기, 타원 마찰 원뿔, impratio 8. 힘 조절 500 Hz, 순서 관리와 지휘 25 Hz.

### 손 모델

시뮬레이션은 제조사의 Wuji Hand 2.2 왼손 MJCF 모델(`left.xml`)을 읽는다. 이 모델은 저장소에 **넣지 않았다**.
Wuji Technology의 [wuji-description](https://github.com/wuji-technology/wuji-description) 패키지(MIT 라이선스)의
`hand2/hand2_2/body/mjcf/left.xml`이다. 경로를 환경 변수로 알려 준다.

```bash
export WUJI_HAND_XML=/path/to/hand2_2/body/mjcf/left.xml
```

없으면 손 모델이 필요한 시험은 건너뛴다.

### 명령

```bash
pip install -e .[dev]
python -m pytest tests                                            # 시험 193개

python -m handctl.tools.run_episode --object egg --force-class GENTLE --mu 0.7 --video
python -m handctl.tools.scenarios --video                         # 고장 상황 11가지
python -m handctl.tools.eval_m1 --rough                           # 기본 도형 60회
python -m handctl.tools.eval_objects --mu 0.5 0.7 1.0 --classes GENTLE FIRM --trials 10

python -m handctl.inhand.coin_flick --mode flip --eval
python -m handctl.inhand.baoding --eval                          # 정해진 동작
python -m handctl.inhand.baoding_mpc --eval                      # 피드백 제어(20초에 몇 분 걸림)
python -m handctl.inhand.pen_spin --eval                         # --mode roll

python docs/graphs/src/make_graphs.py                            # results/의 기록으로 docs/graphs 다시 그리기
```

화면이 없는 컴퓨터에서 영상을 만들려면 `MUJOCO_GL=egl`이 필요하다. 결과는 `runs/`에 쌓인다(저장소에는 넣지 않음).

## 참고 문헌과 아이디어의 출처

설계의 바탕은 논문 네 편이다(그중 하나는 공개 코드도 함께 참고했다).

| 자료 | 가져온 것 | 쓰인 곳 |
|---|---|---|
| **GRIT** [1] — J. Park 외, *Learning Dexterous Grasping from Sparse Taxonomy Guidance*, arXiv:2604.04138, 공개 코드(MIT 라이선스) | 쥐는 방식 분류를 계획과 제어 사이의 약속으로 쓰기, 다가가 쥐기 정책과 그 입출력 약속, 스크립트 들어올리기, 놓침 판정과 다시 쥐기 1회, 교사 → 학생 증류 | 계획과 쥐는 자세(`handctl/planning/`), 단계와 재시도(`handctl/sequencer/`), 학습 파이프라인([pipeline](docs/pipeline.md) 2절), 코드 읽기 노트([docs/notes/grit/](docs/notes/grit/)) |
| **자가감지 손** [2] — H. Wang 외, *Self-Sensing Compliant Anthropomorphic Hand for Speed-Dictated Shared Force Control in Teleoperation*, arXiv:2611.32937 | 손가락별 접촉 상태기계, 접촉 시작·확정 판정, 닫는 속도로 힘 등급 고르기, 힘 목표 규칙(논문이 추정한 손가락당 약 0.5 N과 1 N을 참고), 힘 유지 루프의 꼴, 손가락별 권한, 힘 보정 | 힘 조절(`handctl/regulation/regulator.py`), 권한 정책(`handctl/types.py`), 보정([pipeline](docs/pipeline.md) 3절) |
| **Fingers as Legs** [3] — A. Kazemipour, H. Zheng, R. Katzschmann, arXiv:2609.17172 | 실물 식별로 시뮬레이터 맞추기, 정책과 드라이버 주기 분리, 안전 감시 층, 무작위화 범위 | 루프 주기(`handctl/runtime/loop.py`), 감시(`handctl/supervisor/`), 보정과 무작위화([pipeline](docs/pipeline.md) 2.3절, 3절) |
| **Ruka-v2** [4] — X. Liu, R. Hu 외, arXiv:2603.26660 | 힘줄 구동 손의 관절 ↔ 모터 사상, 원격조작 → 모방학습 데이터 흐름, 열·하중 시험 절차 | 손 추상화([architecture](docs/architecture.md) 3절), 데이터 파이프라인([pipeline](docs/pipeline.md) 4절), 온도 규칙([design](docs/design.md) B.11) |

그 밖에 쓴 자료:

| 자료 | 가져온 것 | 쓰인 곳 |
|---|---|---|
| **Wuji Hand 2.2** [5] — 제조사 문서와 시뮬레이션 모델(참고 손) | 관절 임피던스(MIT 모드) 명령, 제어 주기, 토크 상한, 온도 한계, 우리 손 대신 쓴 MJCF 모델 | MuJoCo 구현(`handctl/hal/sim_mujoco.py`), 매개변수(`handctl/params.py`) |
| 손상 한계 [6, 7] — Křivánek 외 2016(달걀 파괴 하중), Rajendran S 외 arXiv:2207.12552(딸기 쥐는 힘) | 가정한 손상 한계의 참고값 | `handctl/tools/run_episode.py`, [extra tasks](docs/extra-tasks.md) 6절 |

**여기서 새로 설계한 것(어느 자료에도 없음):** 항상 켜진 힘 상한, 강한 힘 등급과 등급별 수치, 시험 들기로 확인하는
파지 성립, 가속 보상을 하는 운반, 받침 접촉을 느껴야 내려놓기, 물체를 들고 있을지 모르면 손을 펴지 않는 원칙과 복구·안전
정지 절차, 이 손의 쥐는 자세 계열(손끝 집기와
앉히는 규칙 포함), 팔이 무게를 느끼지 못하는 물체의 시각 확인, 평가 도구. 설계가 자료와 다른 곳은
[docs/references.md](docs/references.md)에 주장마다 적었다.

### 참고 문헌 목록

1. J. Park, T. Yoon, S. Kim, J.-G. Kim, W. Ye, J. Park, Y. Chai, G. Cho, G. Cho, D. Kim, K. Lee, Y.-J. Kim, S. Choi.
   *Learning Dexterous Grasping from Sparse Taxonomy Guidance.* arXiv:2604.04138, 2026.
   [arXiv](https://arxiv.org/abs/2604.04138) · [project page](https://juhanpark.com/GRIT-project-page/) ·
   [code](https://github.com/juju0111/Grasping_with_Sparse_Taxonomy) (MIT License)
2. H. Wang, Y. Zhang, R. Chen, T. Bonato, J. Eom, K. Junge, C. Pan, B. Dai, Y. Xie, J. Hughes.
   *Self-Sensing Compliant Anthropomorphic Hand for Speed-Dictated Shared Force Control in Teleoperation.*
   arXiv:2611.32937, 2026. [arXiv](https://arxiv.org/abs/2611.32937) ·
   [project page](https://huijiang-wang.github.io/selfsensing-hand/)
3. A. Kazemipour, H. Zheng, R. Katzschmann. *Fingers as Legs: Learning Self-Supported Locomotion and Manipulation with
   an Anthropomorphic Hand.* arXiv:2609.17172, 2026. [arXiv](https://arxiv.org/abs/2609.17172)
4. X. Liu, R. Hu, A. Ojeda Olarte, Z. Chen, K. Ma, C. C. Ji, L. Pinto, R. Bhirangi, I. Guzey. *Ruka-v2: Tendon Driven
   Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning.* arXiv:2603.26660, 2026.
   [arXiv](https://arxiv.org/abs/2603.26660) · [project page](https://ruka-hand-v2.github.io/)
5. Wuji Technology. *wuji-description*: robot model description of the Wuji Hand (URDF, MJCF, USD), including the
   Wuji Hand 2.2 model used here. MIT License. [GitHub](https://github.com/wuji-technology/wuji-description) ·
   [documentation](https://docs.wuji.tech)
6. I. Křivánek, L. Máchal, L. Tunka. *The Effect of Hen Breeds on the Egg Response to the Non Destructive Impact.*
   Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 1191–1198, 2016.
   [doi:10.11118/actaun201664041191](https://doi.org/10.11118/actaun201664041191)
7. V. Rajendran S et al. *Peduncle Gripping and Cutting Force for Strawberry Harvesting Robotic End-effector
   Design.* arXiv:2207.12552, 2022. [arXiv](https://arxiv.org/abs/2207.12552) (딸기를 멍들이지 않는 힘은 이 논문이
    인용한 Dimeas 외 2013에서 가져왔다)

### 출처 표기

- 이 저장소의 모든 그림과 영상에 나오는 손은 Wuji Technology의 wuji-description [5]에 들어 있는 Wuji Hand 2.2 시뮬레이션
  모델(MIT 라이선스, © 2025 Wuji Technology)이다. 우리 손 모델이 나올 때까지 임시로 대신 썼고, 모델 파일은 이 저장소에
  넣지 않았다.
- [docs/notes/grit/](docs/notes/grit/)의 노트는 GRIT 공개 코드 [1](MIT 라이선스, © 2026 juju0111)를 읽고 정리한 것이다
  (파일 이름, 설정값, 줄 번호). `handctl/`에는 GRIT 코드를 넣지 않았다.
- 시뮬레이션은 MuJoCo 4.0.1(Apache License 2.0)로 했다.
- [1]과 [5]의 라이선스 전문은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있다. 결과, 그래프, 구조도, 영상은 모두
  이 프로젝트에서 만들었다.

## 한계

- 시뮬레이션에서만 돌렸다. 강성, 마찰, 토크 상한은 제조사 시뮬레이션 모델의 값이고 관절 마찰(0.003 N·m)은 우리가 넣은
  값이다. 실물 손끝–물체 마찰을 모르는데, 결과 대부분이 그 값에 달려 있다.
- 학습 정책이 아직 없다(다가가 쥐기는 스크립트). 팔 모델이 없다(손목 자세 서보가 팔을 대신한다).
- 시각 확인의 답은 카메라가 아니라 시뮬레이션이 물체 위치로 만든다(거친 조건에서는 잡음과 30 % 무응답).
- 물체는 강체다. 무른 과일의 눌림과 멍은 계산하지 않는다.
  생활 물체 추가 시험에서는 스펀지·휴지의 파지 방향 눌림과 케이블 관절의 굽힘을 모형화했다.
- 손 안 조작 결과는 시뮬레이션의 정확한 시작 조건에서만 성립한다. 실물로 옮길 수준이 아니다.
- 손 안 조작 기록의 대부분(공 두 개, 연필, 동전의 처음 찾은 동작)은 손–물체 마찰이 손끝 값 1.0인 상태에서 얻었다
  (MuJoCo는 닿은 둘 가운데 큰 마찰을 쓴다). 물체의 마찰을 손 접촉에 실제로 적용한 것은 동전 뒤집기와 피드백 제어의
  모델 불일치 시험뿐이다. 공의 마찰을 실제로 적용하면 정해진 동작은 0.8에서 469°, 1.0에서 293°였다(측정 검토).
- 코드는 독립 검토를 세 번(첫 구현, 추가 과제, 그 수정) 받았고, 손 안 조작의 측정은 한 번 따로 검토받았다. 마지막 검토
  뒤에 고친 부분은 다시 검토받지 않았다.

## Authors

DongGi Lee, Kyung-Bo Kim
