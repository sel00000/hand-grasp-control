![Architecture of the grasp–carry–place control stack](docs/figures/architecture.png)

# hand-grasp-control

A control stack that lets an anthropomorphic robot hand pick an object up, carry it and put it down: an architecture and a
detailed design built from four recent papers and the GRIT code, a Python implementation of that design, and its
evaluation in MuJoCo 4.0.1. **Everything here was run in simulation only; nothing has run on a real hand yet.**

[한국어 README](README.ko.md)

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the
> Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the
> Wuji Hand 2.2 format: the left hand's joint layout (20 joints), actuator limits and the manufacturer's simulation
> model. Where this repository names Wuji, it refers to that reference hand and its documentation.

## Contents

- [What is here](#what-is-here)
- [Results](#results)
- [Videos](#videos)
- [How it works](#how-it-works)
- [Pipeline](#pipeline)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [References and where the ideas come from](#references-and-where-the-ideas-come-from)
- [Limitations](#limitations)
- [Authors](#authors)

## What is here

- **Design documents** (English): [architecture](docs/architecture.md), [detailed design](docs/design.md) (stage
  sequence, force regulation, pseudo-code, review history, what the implementation changed),
  [pipeline](docs/pipeline.md) (training, calibration, data, evaluation, milestones),
  [references and evidence](docs/references.md), [results of the extra tasks](docs/extra-tasks.md).
- **Implementation** (`handctl/`): an 11-stage sequencer with recovery and safe stop, a per-finger force regulator
  with an always-on force cap, scripted commanders, a rule-based grasp planner with three grasp-posture families,
  a MuJoCo backend with a joint-impedance hand driver and a wrist pose servo standing in for an arm, simulated
  perception, evaluation tools, and in-hand manipulation experiments.
- **Tests**: 193 (`tests/`).
- **Evidence**: result records (`results/`, with the record of every recorded episode in `results/episodes/`),
  graphs (`docs/graphs/`, redrawn from `results/` by `docs/graphs/src/make_graphs.py`), picture sheets
  (`docs/figures/sheets/`), a diagnostic timeline of every recorded pick-and-place episode
  (`docs/figures/timelines/`), 29 videos (`media/videos/`), and a report with all videos attached, in English
  ([PDF](docs/report/report.en.pdf)) and in Korean ([PDF](docs/report/report.ko.pdf)).

## Results

### Pick, carry and put down three basic shapes

![Basic shapes](docs/graphs/basic-shapes.png)

Firm force class, 20 trials per shape, each with the object position randomized by ±15 mm, the box yaw by ±0.4 rad,
the mass by ±20 % and the pad–object friction drawn from 0.6–1.0:

| Conditions | Box 45 mm | Cylinder Ø45 mm | Ball Ø55 mm | Total |
|---|---|---|---|---|
| Normal | 20 / 20 | 17 / 20 | 20 / 20 | **57 / 60** |
| Rough (stiffness +25 %, joint friction −30 %, gravity model 85 %, sensor and perception noise, 30 % unanswered vision checks) | 20 / 20 | 19 / 20 | 16 / 20 | **55 / 60** |

A trial counts only if the object ends within 3 cm of the place spot, was not dropped on the way and was put down
(not released in the air). 4 of the 57 normal successes dropped the object once during the lift or
carry and picked it up again. Of the 8 failures in both conditions, 7 had a friction of 0.76 or
less.

**Correction.** These numbers were first reported as 60 / 60 and 57 / 60. Those runs had a pad–object friction of
1.0 in every trial: MuJoCo uses the larger friction of two touching bodies and the fingertip pads have 1.0, so the
randomized friction never reached the contact. The numbers above are with the friction really applied and with the
stricter success rule.

![Contact force by force class](docs/graphs/force-classes.png)

| Force class | Target per finger | Measured per finger while carrying (mean, range) | Completed |
|---|---|---|---|
| Gentle | 0.5 N | 0.45 N (0.41–0.49) | 18 / 18 |
| Firm | 1.0 N | 0.73 N (0.44–0.92) | 57 / 60 |
| Power (2.5× heavier objects) | from the weight, at least firm | 0.88 N (0.73–1.32) | 15 / 18 |

**Fault scenarios:** 11 of 11 end as designed (object moved or taken away, too heavy, overheating
before and during the carry, commander stops sending, no support at the place spot, device fault, failed camera
captures). See [Videos](#videos).

### Fragile and small objects

![Success by friction](docs/graphs/small-objects-friction.png)

Gentle force class, 10 trials per cell. The number counts trials in which the object was **never dropped**; "(+n)"
are further trials that dropped it once during the carry and picked it up again.

| Object | Friction 0.5 | Friction 0.7 | Friction 1.0 | Largest force of one fingertip |
|---|---|---|---|---|
| Light bulb (globe Ø60 mm) | 8 / 10 | 10 / 10 | 10 / 10 | 2.5 N |
| Egg (57 × 43 mm) | 2 / 10 | 10 / 10 | 10 / 10 | 2.2 N |
| Grape (Ø22 mm) | 0 / 10 | 0 / 10 | 1 / 10 (+8) | 1.3 N |
| Strawberry (38 × 30 mm) | 1 / 10 | 10 / 10 | 10 / 10 | 1.6 N |
| Chopstick, round Ø6 mm, on rests | 10 / 10 | 10 / 10 | 10 / 10 | 1.4 N |
| Chopstick, square 7 mm, on rests | 10 / 10 | 10 / 10 | 10 / 10 | 1.6 N |

- With a pad friction of 0.7 or more, the bulb, the egg, the strawberry and the chopsticks on rests are carried in
  every trial with the gentle class. At 0.5 the egg and the strawberry are mostly lost (2 and
  1 of 10 carried; the bulb 8 of 10). The real pad friction is not known yet.
- The grape is out of reach of this top-down grasp: the fingertips cannot get under its widest part above a table.
- A chopstick lying flat on the table is refused before the hand moves (10 / 10).
- Squeezing harder does not help: contacts above an object's widest part push it out, more so with more force.
- An egg breaks at 38–57 N between two plates (Křivánek et al. 2016); the largest fingertip force on the egg was
  2.2 N. The objects are rigid bodies in the simulation; bruising is not modelled.

![Forces against damage limits](docs/graphs/forces-vs-limits.png)

![One gentle grasp of an egg](docs/graphs/egg-timeline.png)

| | | |
|---|---|---|
| ![egg](media/previews/grasp-egg.gif) | ![chopstick](media/previews/grasp-chopstick-round.gif) | ![box](media/previews/pick-place-box.gif) |

Details, failure causes and the measurement defects found on the way: [docs/extra-tasks.md](docs/extra-tasks.md).

### In-hand manipulation (palm up)

These tasks are outside the grasp–carry–place design; finger motions were searched in simulation.

| Task | Result |
|---|---|
| Coin flip with the thumb | Rises 83 mm and turns over 2 times (thumb up to 20 rad/s). With the start shifted by up to 1.5 mm and coin friction 0.3–0.8: 9 of 21. Thumb limited to 15 rad/s: 86 mm, 2 turnovers, 3 of 21. Not caught. |
| Two balls rolling around each other | Open loop: 499° in 20 s from one exact start (balls tossed), 0 of 10 with the start shifted by 3 mm. Feedback (sampling-based MPC reading the ball positions): rolls without tossing but stalls at 151°; best of 20 perturbed runs 339°, 0 of 20 full turns. |
| Pencil spinning | On the palm: 36° in 60 s, then stuck. Rolled between thumb and fingers: about 140° in one stroke (31–47° of it with both sides touching), then ejected. |

| | | |
|---|---|---|
| ![coin](media/previews/coin-flip.gif) | ![two balls](media/previews/baoding-feedback-mpc.gif) | ![pencil](docs/graphs/pencil-rotation.png) |

![Coin flip robustness](docs/graphs/coin-flip-robustness.png)
![Two balls](docs/graphs/baoding-rotation.png)

## Videos

| Video | What it shows | Timeline |
|---|---|---|
| [pick-place-box.mp4](media/videos/pick-place-box.mp4) | Box 45 mm, firm class: pick, carry, put down | [png](docs/figures/timelines/pick-place-box.png) |
| [pick-place-cylinder.mp4](media/videos/pick-place-cylinder.mp4) | Cylinder Ø45 mm, firm class | [png](docs/figures/timelines/pick-place-cylinder.png) |
| [pick-place-sphere.mp4](media/videos/pick-place-sphere.mp4) | Ball Ø55 mm, gentle class | [png](docs/figures/timelines/pick-place-sphere.png) |
| [scenario-nominal.mp4](media/videos/scenario-nominal.mp4) | Fault scenarios: normal run | [png](docs/figures/timelines/scenario-nominal.png) |
| [scenario-empty-grasp.mp4](media/videos/scenario-empty-grasp.mp4) | Object taken out of reach before the grasp: closes on nothing, one recovery, stops | [png](docs/figures/timelines/scenario-empty-grasp.png) |
| [scenario-moved-before-grasp.mp4](media/videos/scenario-moved-before-grasp.mp4) | Object moved on the table before the grasp: looks again and picks it there | [png](docs/figures/timelines/scenario-moved-before-grasp.png) |
| [scenario-heavy.mp4](media/videos/scenario-heavy.mp4) | 0.8 kg box: raises the force from the measured weight, puts it down, does not carry it | [png](docs/figures/timelines/scenario-heavy.png) |
| [scenario-lost-in-carry.mp4](media/videos/scenario-lost-in-carry.mp4) | Object taken from the hand during the carry: notices, releases, picks it again | [png](docs/figures/timelines/scenario-lost-in-carry.png) |
| [scenario-thermal-in-carry.mp4](media/videos/scenario-thermal-in-carry.mp4) | Joint at 86 °C during the carry: puts the object down, releases, stops | [png](docs/figures/timelines/scenario-thermal-in-carry.png) |
| [scenario-hot-before-grasp.mp4](media/videos/scenario-hot-before-grasp.mp4) | 81 °C before the grasp: does not grasp | [png](docs/figures/timelines/scenario-hot-before-grasp.png) |
| [scenario-policy-dies.mp4](media/videos/scenario-policy-dies.mp4) | The approach commander stops sending: targets frozen after 80 ms, safe stop after 300 ms | [png](docs/figures/timelines/scenario-policy-dies.png) |
| [scenario-no-support.mp4](media/videos/scenario-no-support.mp4) | Place spot off the table: support not felt, holds the object and calls the operator | [png](docs/figures/timelines/scenario-no-support.png) |
| [scenario-device-fault.mp4](media/videos/scenario-device-fault.mp4) | Device fault during the carry: emergency stop (motors off, the object falls) | [png](docs/figures/timelines/scenario-device-fault.png) |
| [scenario-bad-perception.mp4](media/videos/scenario-bad-perception.mp4) | Camera captures fail repeatedly: stops without moving | [png](docs/figures/timelines/scenario-bad-perception.png) |
| [grasp-egg.mp4](media/videos/grasp-egg.mp4) | Egg, gentle class, friction 0.7 | [png](docs/figures/timelines/grasp-egg.png) |
| [grasp-bulb.mp4](media/videos/grasp-bulb.mp4) | Light bulb, gentle class, friction 0.7 | [png](docs/figures/timelines/grasp-bulb.png) |
| [grasp-strawberry.mp4](media/videos/grasp-strawberry.mp4) | Strawberry, gentle class, friction 0.7 | [png](docs/figures/timelines/grasp-strawberry.png) |
| [grasp-grape.mp4](media/videos/grasp-grape.mp4) | Grape, gentle class, friction 1.0 (dropped once during the carry, picked again) | [png](docs/figures/timelines/grasp-grape.png) |
| [grasp-chopstick-round.mp4](media/videos/grasp-chopstick-round.mp4) | Round chopstick (Ø6 mm) on two rests, put on two other rests | [png](docs/figures/timelines/grasp-chopstick-round.png) |
| [grasp-chopstick-square.mp4](media/videos/grasp-chopstick-square.mp4) | Square chopstick (7 mm) on rests | [png](docs/figures/timelines/grasp-chopstick-square.png) |
| [coin-flip.mp4](media/videos/coin-flip.mp4) | Coin flip with the thumb: rises 83 mm and turns over twice (slow motion) |  |
| [coin-flip-speed-limited.mp4](media/videos/coin-flip-speed-limited.mp4) | A motion searched with the thumb limited to 15 rad/s: rises 86 mm, turns over 2 times |  |
| [coin-flick-first-search.mp4](media/videos/coin-flick-first-search.mp4) | First search result: rises 239 mm but never turns over (spins and wobbles) |  |
| [coin-flick-first-search-limited.mp4](media/videos/coin-flick-first-search-limited.mp4) | The first search method again, with the thumb limited to 15 rad/s (a separately found motion) |  |
| [baoding-open-loop.mp4](media/videos/baoding-open-loop.mp4) | Two balls, open-loop motion: 499° from one exact start (balls tossed) |  |
| [baoding-open-loop-alternative.mp4](media/videos/baoding-open-loop-alternative.mp4) | Two balls, an alternative open-loop motion: 301° from the exact start; 1 of 10 shifted starts made more than a full turn with both balls kept (732°) |  |
| [baoding-feedback-mpc.mp4](media/videos/baoding-feedback-mpc.mp4) | Two balls, feedback control: rolls without tossing, stalls near 150° |  |
| [pencil-palm-spin.mp4](media/videos/pencil-palm-spin.mp4) | Pencil on the palm: turns 36° and stops |  |
| [pencil-roll.mp4](media/videos/pencil-roll.mp4) | Pencil rolled between thumb and fingers: about 140°, then ejected |  |

The timeline of an episode shows its stages, each finger's state, the commanded and applied closing torques, the
true contact forces on the object and the arm-load estimate over time; the episode's record is
`results/episodes/<video>/result.json`.

## How it works

![Stage sequence](docs/figures/stages.png)

- **Sequencer (25 Hz)** moves through the stages on events, not on a clock: a stage ends when its condition is met
  (grasp established, test lift passed, support contact felt, ...). On failure it recovers (if it may be holding,
  it puts the object down first, releases, backs off, looks again; one retry, two re-plans) or stops safely; it
  never opens the hand to let go in the air (an emergency stop on a device fault switches the motors off, and then
  the object falls).
- **Commanders (25 Hz)** say where the wrist and the fingers should go: scripts today, a learned grasp policy and
  teleoperation later, all with the same command format.
- **Regulator (500 Hz)** decides how hard: a force cap that is always on, a per-finger state machine
  (MONITOR → DETECT → REGULATE → RETURN), a force-hold loop with a force ladder, acceleration feed-forward while
  carrying. The **supervisor** watches limits, temperature and lost commands.
- **Hand driver (1 kHz)** applies the joint-impedance law τ = Kp(q_d − q) + Kd(q̇_d − q̇) + τ_ff with effort caps.
- **Planner** chooses the grasp posture family (tripod, four-finger wrap, fingertip pinch), the approach, the force
  class and the place spot; rule-based for now.

The full design: [docs/architecture.md](docs/architecture.md), [docs/design.md](docs/design.md).

## Pipeline

![Pipeline](docs/figures/pipeline.png)

Calibration on the real hand feeds both the simulation (actuator model, randomization ranges) and the runtime (force
model, thresholds, limits); a learned grasp policy and imitation-learning commanders come from simulation training
and teleoperation; an evaluation gate stands between every two hardware stages. Milestones M0 (design) and M1
(simulation with scripted closing) are done; M2–M6 are planned. Details: [docs/pipeline.md](docs/pipeline.md).

## Running it

### Environment used for all results

| Software | Version |
|---|---|
| Python | 3.12.16 |
| MuJoCo | 4.0.1 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| PyYAML | 6.0.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| pytest | 9.2.0 |

Ubuntu 26.04.1 LTS on WSL2 (Windows), Intel Core i5-13400, 16 GB RAM. Simulation: time step 1 ms (1 kHz physics and
hand driver), implicit-fast integrator, elliptic friction cone, impratio 8; regulator 500 Hz; sequencer and
commanders 25 Hz.

### Hand model

The simulation loads the manufacturer's MJCF model of the left Wuji Hand 2.2 (`left.xml`), which is **not included**
in this repository. It is part of Wuji Technology's [wuji-description](https://github.com/wuji-technology/wuji-description)
package (MIT License), at `hand2/hand2_2/body/mjcf/left.xml`. Point to it with an environment variable:

```bash
export WUJI_HAND_XML=/path/to/hand2_2/body/mjcf/left.xml
```

Without it, the tests that need the hand model are skipped.

### Commands

```bash
pip install -e .[dev]
python -m pytest tests                                            # 193 tests

python -m handctl.tools.run_episode --object egg --force-class GENTLE --mu 0.7 --video
python -m handctl.tools.scenarios --video                         # 11 fault scenarios
python -m handctl.tools.eval_m1 --rough                           # basic shapes, 60 trials
python -m handctl.tools.eval_objects --mu 0.5 0.7 1.0 --classes GENTLE FIRM --trials 10

python -m handctl.inhand.coin_flick --mode flip --eval
python -m handctl.inhand.baoding --eval                          # open loop
python -m handctl.inhand.baoding_mpc --eval                      # feedback (slow: minutes per 20 s)
python -m handctl.inhand.pen_spin --eval                         # --mode roll

python docs/graphs/src/make_graphs.py                            # redraw docs/graphs from results/
```

Videos need `MUJOCO_GL=egl` on a machine without a display. Outputs go to `runs/` (not part of the repository).

## Repository layout

```
handctl/            the control stack
  sequencer/          stages, recovery, safe stop
  regulation/         per-finger force regulator
  supervisor/         limits, temperature, command loss
  commanders/, arm/   scripted commanders, wrist trajectories
  planning/           rule-based planner, grasp-posture families (synthesis tool)
  hal/                MuJoCo backend: joint-impedance hand driver, wrist pose servo
  perception/         simulated camera and vision checks
  runtime/            the 25 / 500 / 1000 Hz loop, metrics
  tools/              episodes, scenarios, evaluations, video
  inhand/             palm-up rig, motion search, coin, balls, pencil, sampling MPC
configs/            parameters and grasp templates
tests/              193 tests
docs/               design documents, figures, graphs, report (PDF, English and Korean)
  figures/timelines/  diagnostic timeline of each recorded pick-and-place episode
  graphs/src/         the script that draws docs/graphs from results/
media/videos/       29 videos;  media/previews/  short GIFs
results/            evaluation records (JSON); episodes/: the record of each recorded episode
```

## References and where the ideas come from

The design is built on four papers, one of them together with its released code:

| Source | What we took from it | Where it is used |
|---|---|---|
| **GRIT** [1] — J. Park et al., *Learning Dexterous Grasping from Sparse Taxonomy Guidance*, arXiv:2604.04138, and its code release (MIT license) | grasp taxonomy as the interface between planner and controller; the approach-and-grasp policy and its observation / action contract; the scripted lift; drop detection and one re-grasp retry; teacher → student distillation | planner and grasp templates (`handctl/planning/`), sequencer stages and retry (`handctl/sequencer/`), training pipeline ([pipeline](docs/pipeline.md) §2), code-reading notes ([docs/notes/grit/](docs/notes/grit/)) |
| **Self-sensing hand** [2] — H. Wang et al., *Self-Sensing Compliant Anthropomorphic Hand for Speed-Dictated Shared Force Control in Teleoperation*, arXiv:2611.32937 | per-finger contact state machine; contact onset and confirmation; choosing the force class from the closing speed; the force-target rule (with the paper's estimates of about 0.5 N gentle and 1 N firm per finger); the form of the force-hold loop; per-finger authority; force calibration | regulator (`handctl/regulation/regulator.py`), authority policy (`handctl/types.py`), calibration ([pipeline](docs/pipeline.md) §3) |
| **Fingers as Legs** [3] — A. Kazemipour, H. Zheng, R. Katzschmann, *Fingers as Legs: Learning Self-Supported Locomotion and Manipulation with an Anthropomorphic Hand*, arXiv:2609.17172 | calibrating the simulator from hardware identification; separate policy and driver rates; a safety supervision layer; randomization ranges | loop rates (`handctl/runtime/loop.py`), supervisor (`handctl/supervisor/`), calibration and randomization ([pipeline](docs/pipeline.md) §2.3, §3) |
| **Ruka-v2** [4] — X. Liu, R. Hu et al., *Ruka-v2: Tendon Driven Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning*, arXiv:2603.26660 | joint ↔ motor mapping for tendon-driven hands; teleoperation → imitation-learning data flow; thermal and load test procedure | hand abstraction ([architecture](docs/architecture.md) §3), data pipeline ([pipeline](docs/pipeline.md) §4), thermal rules ([design](docs/design.md) B.11) |

Other sources:

| Source | What we took from it | Where it is used |
|---|---|---|
| **Wuji Hand 2.2** [5] — manufacturer documentation and simulation model (reference hand) | joint-impedance (MIT-mode) command, control rates, torque caps, thermal limits; the MJCF model used as a stand-in for our hand | MuJoCo backend (`handctl/hal/sim_mujoco.py`), parameters (`handctl/params.py`) |
| **MuJoCo** [6] — E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012 | physics simulation (version 4.0.1) | `handctl/hal/sim_mujoco.py` |
| **Cross-entropy method** [7] — P.-T. de Boer, D. P. Kroese, S. Mannor, R. Y. Rubinstein, *A Tutorial on the Cross-Entropy Method*, Annals of Operations Research 134, 2005 | search of open-loop finger motions | `handctl/inhand/search.py` |
| **MPPI** [8] — G. Williams et al., *Information Theoretic MPC for Model-Based Reinforcement Learning*, ICRA 2017; **PDDM** [9] — A. Nagabandi, K. Konolige, S. Levine, V. Kumar, *Deep Dynamics Models for Learning Dexterous Manipulation*, CoRL 2019 | sampling-based model-predictive control with time-correlated noise; the two-ball (Baoding) task | `handctl/inhand/mpc.py`, `handctl/inhand/baoding_mpc.py` |
| Damage limits [10–12] — I. Křivánek, L. Máchal, L. Tunka, Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 2016 (egg rupture force); J. Simeonovová, J. Buchar, same journal 52(5), 2004; V. Rajendran S et al., arXiv:2207.12552, 2022 (strawberry gripping force) | reference values for the assumed damage limits | `handctl/tools/run_episode.py`, [extra tasks](docs/extra-tasks.md) §6 |

**Designed here (in none of the sources):** the always-on force cap; the power class and the values of the force
classes; the grasp-established check with a test lift; carrying with acceleration compensation; putting down only on
felt support contact; the rule never to open a hand that may hold the object, with the recovery and safe-stop
procedures; the grasp-posture families for this hand, including the fingertip pinch and its
seating rule; vision checks for objects the arm cannot weigh; the evaluation tools. Where the design departs from the
sources, [docs/references.md](docs/references.md) says so claim by claim.

### Reference list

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
6. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS 2012,
   pp. 5026–5033. [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109) · software:
   [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) (Apache License 2.0; version 4.0.1 used here)
7. P.-T. de Boer, D. P. Kroese, S. Mannor, R. Y. Rubinstein. *A Tutorial on the Cross-Entropy Method.* Annals of
   Operations Research 134(1), 19–67, 2005. [doi:10.1007/s10479-005-5724-z](https://doi.org/10.1007/s10479-005-5724-z)
8. G. Williams et al. *Information Theoretic MPC for Model-Based Reinforcement Learning.* IEEE ICRA 2017.
   [doi:10.1109/ICRA.2017.7989202](https://doi.org/10.1109/ICRA.2017.7989202)
9. A. Nagabandi, K. Konolige, S. Levine, V. Kumar. *Deep Dynamics Models for Learning Dexterous Manipulation.*
   CoRL 2019, PMLR 100:1101–1112. [arXiv:1909.11652](https://arxiv.org/abs/1909.11652)
10. I. Křivánek, L. Máchal, L. Tunka. *The Effect of Hen Breeds on the Egg Response to the Non Destructive Impact.*
    Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 1191–1198, 2016.
    [doi:10.11118/actaun201664041191](https://doi.org/10.11118/actaun201664041191)
11. J. Simeonovová, J. Buchar. *On the identification of the eggshell elastic properties under quasistatic
    compression.* Acta Univ. Agric. Silvic. Mendelianae Brun. 52(5), 73–82, 2004.
    [doi:10.11118/actaun200452050073](https://doi.org/10.11118/actaun200452050073)
12. V. Rajendran S et al. *Peduncle Gripping and Cutting Force for Strawberry Harvesting Robotic End-effector
    Design.* arXiv:2207.12552, 2022. [arXiv](https://arxiv.org/abs/2207.12552) (we use its citation of Dimeas et al., 2013,
    for the force a strawberry takes without bruising)

### Attribution

- The hand in every picture and video of this repository is the Wuji Hand 2.2 simulation model from Wuji Technology's
  wuji-description [5] (MIT License, © 2025 Wuji Technology), used as a temporary stand-in for our own hand. The
  model files are not included here.
- The notes in [docs/notes/grit/](docs/notes/grit/) describe the GRIT code release [1] (MIT License, © 2026 juju0111):
  file names, configuration values and line references. No GRIT code is included in `handctl/`.
- The simulation runs on MuJoCo [6] (Apache License 2.0).
- The license texts of [1] and [5] are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All results, graphs,
  diagrams and videos were produced in this project.

## Limitations

- Simulation only. Stiffness, friction and torque caps come from the manufacturer's simulation model; the joint
  friction (0.003 N·m) was added by us. The pad–object friction of the real hand is unknown and decides most results.
- No learned policy yet: approach and grasp are scripted. No arm model: a wrist pose servo stands in for the arm.
- The vision checks are answered by the simulation from object positions (with noise and 30 % unanswered checks in
  rough conditions), not by a camera.
- Objects are rigid; squeezing and bruising of soft fruit are not modelled.
- The in-hand results hold for exact start conditions in simulation; none is ready for a real hand.
- Most in-hand records (two balls, pencil, the first coin search) were made with the hand–object friction at the
  pads' 1.0, because MuJoCo uses the larger friction of two touching bodies; only the coin flip and the feedback
  control's model-mismatch runs apply the object's own friction to the hand. With the balls' friction really applied,
  the open-loop ball motion gives 469° at 0.8 and 293° at 1.0 (measurement review).
- The code was reviewed independently three times (the first implementation, the extra tasks, the fixes from that
  review) and the in-hand measurements once; the fixes made after the last review have not been reviewed again.

## Authors

DongGi Lee, Kyung-Bo Kim
