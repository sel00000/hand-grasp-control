# Household pick-and-place benchmark · 생활 물체 파지·운반

MuJoCo 4.0.1 · Wuji Hand 2.2 left-hand model · 2026-12-03

평평한 식탁에서 420회, 케이블 파지 위치와 받침 조건을 바꿔 40회 시험했다. 같은 시드를 조건 간에 짝지어 비교했다. The 11 full-length GIFs show the same preselected seed for every recorded setup. [한국어 결과와 GIF](../../README.ko.md#생활-물체-pick-and-place) · [English results and GIFs](../../README.md#household-pick-and-place-by-material)

| Records | Coverage |
|---|---|
| [Tabletop trials](sweep.json) · [condition counts](conditions.csv) · [material totals](materials.csv) | 7 object/pose combinations × 2 force classes × 3 friction settings × 10 seeds = 420 |
| [Support and connector trials](support/sweep.json) · [condition counts](support/conditions.csv) | 4 additional setups × 10 seeds = 40. Cable mid-span on rests, connector on table and on rests, and chip on rests |
| [Episode records and 100 Hz signals](../episodes/household/) · [timelines](../../docs/figures/timelines/household/) · [full GIFs](../../media/household/) | GENTLE, nominal friction 0.7, seed 3000. Each recording preserves every frame at 640 × 480 and 12.5 fps |

The success gallery also includes a full replay of an existing tissue-wad trial (GENTLE, nominal friction 0.7, seed 3007). It counts once in the 420 tabletop trials. 휴지 뭉치 성공 시드의 전체 영상과 그래프도 볼 수 있다. [Full GIF](../../media/household/deformable/tissue-wad-success-3007.gif) · [Trial record](../episodes/household/deformable/tissue-wad-success-3007/trial.json) · [Timeline](../../docs/figures/timelines/household/deformable/tissue-wad-success-3007.png)

## Conditions · 시험 조건

The tabletop trials use seeds 3000–3009, lateral start offsets of ±10 mm per axis, a ±15% change in true mass, and ±10% variation around nominal sliding friction (0.5, 0.7 or 1.0). The commanded force per force-controlled finger is 0.5 N for GENTLE and 1.0 N for FIRM. The target on the 400 mm-high table is 200 mm along x and 100 mm along y from the nominal starting position. The comparison uses 15 mm-high rests at both pickup and placement, or the connector as the grasp point on the bare table. Those trials use GENTLE and nominal friction 0.7.

아래 치수·질량·재료 특성은 시뮬레이션 입력값이다. The spring parameters and chip damage threshold are assumed model values.

| 재료군 / Class | 물체 / Object | Nominal dimensions and mass | Model |
|---|---|---|---|
| 강체 / Rigid | 건전지 / AA battery | Ø14.5 × 50.5 mm, 23 g | Rigid cylinder, lying or upright |
| 강체 / Rigid | 페트병 뚜껑 / Bottle cap | Ø30 × 16 mm, 2.3 g | Exterior cylindrical grasp surface |
| 유연체 / Deformable | 스펀지 / Sponge | 44 × 70 × 36 mm, 10 g | Two sliding faces, 240 N/m and up to 8 mm of inward travel per face |
| 유연체 / Deformable | 휴지 뭉치 / Crumpled tissue | 40 × 48 × 40 mm, 3 g | Two asymmetric lobes, 120 N/m and up to 7 mm of inward travel per face |
| 케이블 하네스 / Cable harness | 충전 케이블 / Charging cable | 310 mm long, Ø4 mm, 15 g | Nine segments, eight ball joints and two 12 × 20 × 7 mm connectors, both ends free |
| 취성물 / Brittle | 감자칩 / Potato chip | About 48 × 34 mm, 1.4 mm thick, 2 g | Five strips approximate a curved chip. The evaluator flags loads above 1 N |

## Scoring · 판정

| Measure | Rule |
|---|---|
| Pick · `picked_up` | During one grasp attempt the reference point rises ≥5 mm above its height at grasp onset. The thumb and an opposing finger each exert >0.01 N. The entire object stays off external supports for at least 0.10 s. All cable links and both connectors count. |
| Place attempts · `release_attempted` | The hand starts opening at the target (P9). This is the denominator for Place. A dash in the README means zero attempts. |
| Place · `place_success` | After release and retreat, the object rests on a support, within 30 mm horizontally and 10 mm vertically of the target, moving below 0.05 m/s. Residual force from each hand link is ≤0.01 N. Settling after opening is limited to 3 mm, or 6 mm if already touching a support. |
| Pick-and-place · `clean_transfer` | Both Pick and Place pass, with no support contact during lift or carry on any attempt and no damage flag. The chip flag uses the maximum normal load from one hand link or from all support contacts after settling. Peak forces are sampled at 1 kHz. |

Pick과 Pick-and-place의 분모는 전체 시행이며, Place의 분모는 목표에서 손을 열기 시작한 시행이다. 받침 위 감자칩은 8회 들렸고 1회 안정적으로 놓였지만, 그 시도에서 가정한 하중 한계를 넘었다. 케이블은 커넥터만 올라가도 나머지 선이 받침에 닿아 있으면 전체 들기 조건을 충족하지 못한다.

The four summary plots can be redrawn from the published records with `python docs/graphs/src/make_household_graphs.py` from the repository root. The Korean figures use a Hangul font. [Plot source](../../docs/graphs/src/make_household_graphs.py)
