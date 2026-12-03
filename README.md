# hand-grasp-control

A control stack that lets an anthropomorphic robot hand pick an object up, carry it and put it down: an architecture and a
detailed design built from four recent papers and the GRIT code, a Python implementation of that design, and its
evaluation in MuJoCo 4.0.1. **Everything here was run in simulation only; nothing has run on a real hand yet.**

[한국어 README](README.ko.md)

![Architecture of the grasp–carry–place control stack](docs/figures/architecture.png)

## Successful task recordings

This **4 min 12 s** GIF plays 16 complete recordings in sequence. The hand picks up and places 12 objects, flips a coin twice in the air under two thumb-speed settings, and recovers from two disturbances to finish delivery. The inline GIF has the same running time at a lower frame rate. The coin clips retain their original slow motion.

<p align="center"><a href="media/success/full-tasks.gif?raw=1"><img src="media/success/full-tasks-inline.gif" width="540" alt="Sixteen complete MuJoCo recordings covering pick-and-place, coin flips and recovery"></a></p>

[Full-frame GIF](media/success/full-tasks.gif?raw=1) · [Seek through the MP4](media/success/full-tasks.mp4) · [Results and graphs by material](#household-pick-and-place-by-material)

| Start | Task | Full GIFs by object or trial |
|---|---|---|
| 0:00 | Household · rigid | [Upright AA battery](media/household/rigid/aa-battery-upright.gif) |
| 0:14.80 | Household · deformable | [Sponge](media/household/deformable/sponge.gif) · [Tissue wad](media/household/deformable/tissue-wad-success-3007.gif) |
| 1:11.12 | Basic shapes | [Box](media/success/shapes/pick-place-box.gif) · [Cylinder](media/success/shapes/pick-place-cylinder.gif) · [Sphere](media/success/shapes/pick-place-sphere.gif) |
| 1:51.92 | Small or fragile objects | [Light bulb](media/success/small-objects/grasp-bulb.gif) · [Egg](media/success/small-objects/grasp-egg.gif) · [Grape](media/success/small-objects/grape-success-3005.gif) · [Strawberry](media/success/small-objects/grasp-strawberry.gif) |
| 2:49.96 | Chopsticks on rests | [Round chopstick](media/success/small-objects/grasp-chopstick-round.gif) · [Square chopstick](media/success/small-objects/grasp-chopstick-square.gif) |
| 3:18.84 | In-hand manipulation | [Coin flip · 83 mm](media/success/in-hand/coin-flip.gif) · [Thumb capped at 15 rad/s · 86 mm](media/success/in-hand/coin-flip-speed-limited.gif) |
| 3:29.64 | Recovery and delivery | [Regrasp a moved object](media/success/scenarios/scenario-moved-before-grasp.gif) · [Recover a dropped object](media/success/scenarios/scenario-lost-in-carry.gif) |

On the tabletop, the upright battery and sponge each reached the target in 60/60 trials. The tissue wad did so in 2/60. The tissue and grape recordings replay successful seeds from the original benchmarks.

<details>
<summary>Timelines, original videos and scores for the tissue and grape replays</summary>

| Object | Seed | Nominal friction | Episode record |
|---|---:|---:|---|
| Tissue wad | 3007 | 0.7 | [Zero carry drops](results/episodes/household/deformable/tissue-wad-success-3007/trial.json) · [Timeline](docs/figures/timelines/household/deformable/tissue-wad-success-3007.png) · [Original MP4](media/success/originals/tissue-3007.mp4) |
| Grape | 3005 | 1.0 | [Zero carry drops](results/episodes/grasp-grape-success-3005/trial.json) · [Timeline](docs/figures/timelines/grasp-grape-success-3005.png) · [Original MP4](media/success/originals/grape-3005.mp4) |

</details>

<details>
<summary>Full GIFs and checks for all 11 normal, recovery and protective-stop scenarios</summary>

Each scenario passed the response checks linked below.

| Full scenario GIF | Verified response |
|---|---|
| [Normal operation](media/success/shapes/pick-place-box.gif) | [Places the box at the target](results/episodes/scenario-nominal/scenario.json) |
| [Regrasp a moved object](media/success/scenarios/scenario-moved-before-grasp.gif) | [Finds the moved object on the second attempt and places it](results/episodes/scenario-moved-before-grasp/scenario.json) |
| [Recover a dropped object](media/success/scenarios/scenario-lost-in-carry.gif) | [Detects the drop, backs off, regrasps and delivers](results/episodes/scenario-lost-in-carry/scenario.json) |
| [Perception failure](media/success/scenarios/scenario-bad-perception.gif) | [Stops before the hand moves](results/episodes/scenario-bad-perception/scenario.json) |
| [Hot before grasp](media/success/scenarios/scenario-hot-before-grasp.gif) | [Stops before touching the object](results/episodes/scenario-hot-before-grasp/scenario.json) |
| [Empty grasp](media/success/scenarios/scenario-empty-grasp.gif) | [Detects an empty grasp, retries and stops with the hand open](results/episodes/scenario-empty-grasp/scenario.json) |
| [Overweight object](media/success/scenarios/scenario-heavy.gif) | [Leaves the load on the table and stops](results/episodes/scenario-heavy/scenario.json) |
| [Command loss](media/success/scenarios/scenario-policy-dies.gif) | [Detects the loss of commands and stops](results/episodes/scenario-policy-dies/scenario.json) |
| [Overheating in transit](media/success/scenarios/scenario-thermal-in-carry.gif) | [Sets the object on the table and opens the hand](results/episodes/scenario-thermal-in-carry/scenario.json) |
| [Missing support](media/success/scenarios/scenario-no-support.gif) | [Holds the object and calls the operator](results/episodes/scenario-no-support/scenario.json) |
| [Device fault](media/success/scenarios/scenario-device-fault.gif) | [Triggers an emergency stop, halts the arm and calls the operator](results/episodes/scenario-device-fault/scenario.json) |

</details>

The horizontal battery, bottle cap, charging cable and potato chip each had zero complete transfers. The results below also report how far the two balls rolled and the pencil turned. [Household benchmark](results/household/README.md) · [In-hand results](#in-hand-manipulation-palm-up)

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the
> Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the
> Wuji Hand 2.2 format: the left hand's joint layout (20 joints), actuator limits and the manufacturer's simulation
> model. Where this repository names Wuji, it refers to that reference hand and its documentation.

## Contents

- [Successful task recordings](#successful-task-recordings)
- [What is here](#what-is-here)
- [Results](#results)
  - [Household pick-and-place by material](#household-pick-and-place-by-material)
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

### Household pick-and-place by material

An upright AA battery and a sponge each completed **60/60** tabletop transfers. The hand lifted the crumpled tissue in **59/60** trials and completed the transfer in **2/60**.

The left Wuji Hand 2.2 simulation ran 420 bare-table trials and 40 additional trials varying the support or the cable grasp point. Each tabletop object and pose was tested across two force classes (GENTLE, FIRM) and three nominal friction coefficients (0.5, 0.7, 1.0), with 10 trials per combination.

Pick and pick-and-place use all trials as their denominator. Place uses the trials in which the hand began opening at the target. A dash means the release stage was never reached.

| Material class | Object and pose on the table | Pick | Place | Pick-and-place |
|---|---|---:|---:|---:|
| Rigid objects | AA battery · upright | 60/60 | 60/60 | **60/60** |
| Rigid objects | AA battery · lying | 0/60 | — | **0/60** |
| Rigid objects | Bottle cap | 0/60 | — | **0/60** |
| Deformable objects | Sponge | 60/60 | 60/60 | **60/60** |
| Deformable objects | Crumpled tissue | 59/60 | 2/26 | **2/60** |
| Cable harness | Charging cable · mid-span | 0/60 | — | **0/60** |
| Brittle objects | Potato chip | 0/60 | — | **0/60** |

![Pick, place and full-transfer outcomes by friction and force class](docs/graphs/household/pick-place.png)

[Totals by material](results/household/materials.csv) · [Counts by condition](results/household/conditions.csv) · [Trial records and scoring rules](results/household/README.md)

Each GIF plays the **entire recording** for seed 3000, GENTLE, nominal friction 0.7. Click to open it at 640 × 480. A 0.56 s recording includes the planning stop and the settling period.

#### Rigid objects

The planner stopped before the hand moved toward the horizontal battery. The fingertips contacted the cap in all 60 trials, but the cap failed the test lift.

<table>
<tr>
<td width="33%" valign="top"><strong>AA battery · upright</strong><br><a href="media/household/rigid/aa-battery-upright.gif"><img src="media/household/rigid/aa-battery-upright.gif" width="100%" alt="AA battery · upright"></a><br>Placed at the target<br><a href="media/household/rigid/aa-battery-upright.gif">Full GIF (14.80 s)</a> · <a href="docs/figures/timelines/household/rigid/aa-battery-upright.png">Timeline</a></td>
<td width="33%" valign="top"><strong>AA battery · lying</strong><br><a href="media/household/rigid/aa-battery-lying.gif"><img src="media/household/rigid/aa-battery-lying.gif" width="100%" alt="AA battery · lying"></a><br>Stopped during planning<br><a href="media/household/rigid/aa-battery-lying.gif">Full GIF (0.56 s)</a> · <a href="docs/figures/timelines/household/rigid/aa-battery-lying.png">Timeline</a></td>
<td width="33%" valign="top"><strong>Bottle cap</strong><br><a href="media/household/rigid/bottle-cap.gif"><img src="media/household/rigid/bottle-cap.gif" width="100%" alt="Bottle cap"></a><br>Fingertips touched the cap. Test lift failed.<br><a href="media/household/rigid/bottle-cap.gif">Full GIF (9.92 s)</a> · <a href="docs/figures/timelines/household/rigid/bottle-cap.png">Timeline</a></td>
</tr>
</table>

#### Deformable objects

Peak compression of the sponge, summed over its two moving faces, ranged from 8.69–8.94 mm with GENTLE and 12.69–13.46 mm with FIRM. The last panel of each timeline shows compression.

<table>
<tr>
<td width="50%" valign="top"><strong>Sponge</strong><br><a href="media/household/deformable/sponge.gif"><img src="media/household/deformable/sponge.gif" width="100%" alt="Sponge"></a><br>Compressed during transport and placed at the target<br><a href="media/household/deformable/sponge.gif">Full GIF (14.32 s)</a> · <a href="docs/figures/timelines/household/deformable/sponge.png">Timeline</a></td>
<td width="50%" valign="top"><strong>Crumpled tissue</strong><br><a href="media/household/deformable/tissue-wad.gif"><img src="media/household/deformable/tissue-wad.gif" width="100%" alt="Crumpled tissue"></a><br>Picked up, then stopped when support could not be confirmed<br><a href="media/household/deformable/tissue-wad.gif">Full GIF (60.40 s)</a> · <a href="docs/figures/timelines/household/deformable/tissue-wad.png">Timeline</a></td>
</tr>
</table>

#### Cable harness

The 4 mm cable could not be picked up at mid-span on 15 mm rests (0/10) or by the connector on the table (0/10). On rests the hand contacted the connector in all 10 trials and raised it 112 mm in the recorded trial. Part of the cable touched a support during transport in every trial, so whole-cable transfers scored 0/10.

<table>
<tr>
<td width="50%" valign="top"><strong>Charging cable, mid-span · table</strong><br><a href="media/household/cable-harness/midspan-table.gif"><img src="media/household/cable-harness/midspan-table.gif" width="100%" alt="Charging cable, mid-span · table"></a><br>Stopped during planning<br><a href="media/household/cable-harness/midspan-table.gif">Full GIF (0.56 s)</a> · <a href="docs/figures/timelines/household/cable-harness/midspan-table.png">Timeline</a></td>
<td width="50%" valign="top"><strong>Charging cable, mid-span · rests</strong><br><a href="media/household/cable-harness/midspan-rests.gif"><img src="media/household/cable-harness/midspan-rests.gif" width="100%" alt="Charging cable, mid-span · rests"></a><br>Stopped during planning<br><a href="media/household/cable-harness/midspan-rests.gif">Full GIF (0.56 s)</a> · <a href="docs/figures/timelines/household/cable-harness/midspan-rests.png">Timeline</a></td>
</tr>
<tr>
<td width="50%" valign="top"><strong>Charging cable, connector · table</strong><br><a href="media/household/cable-harness/connector-table.gif"><img src="media/household/cable-harness/connector-table.gif" width="100%" alt="Charging cable, connector · table"></a><br>Stopped during planning<br><a href="media/household/cable-harness/connector-table.gif">Full GIF (0.56 s)</a> · <a href="docs/figures/timelines/household/cable-harness/connector-table.png">Timeline</a></td>
<td width="50%" valign="top"><strong>Charging cable, connector · rests</strong><br><a href="media/household/cable-harness/connector-rests.gif"><img src="media/household/cable-harness/connector-rests.gif" width="100%" alt="Charging cable, connector · rests"></a><br>The connector moved while part of the cable touched a support<br><a href="media/household/cable-harness/connector-rests.gif">Full GIF (14.08 s)</a> · <a href="docs/figures/timelines/household/cable-harness/connector-rests.png">Timeline</a></td>
</tr>
</table>

#### Brittle objects

On 15 mm rests the hand lifted the chip in 8/10 trials and placed it in the one trial that reached release. One hand link applied 1.227 N in that trial. Nine trials exceeded the assumed 1 N damage limit and full transfers scored 0/10. The fracture strength of a physical chip has not been measured.

<table>
<tr>
<td width="50%" valign="top"><strong>Potato chip · table</strong><br><a href="media/household/brittle/potato-chip-table.gif"><img src="media/household/brittle/potato-chip-table.gif" width="100%" alt="Potato chip · table"></a><br>Stopped during planning<br><a href="media/household/brittle/potato-chip-table.gif">Full GIF (0.56 s)</a> · <a href="docs/figures/timelines/household/brittle/potato-chip-table.png">Timeline</a></td>
<td width="50%" valign="top"><strong>Potato chip · rests</strong><br><a href="media/household/brittle/potato-chip-rests.gif"><img src="media/household/brittle/potato-chip-rests.gif" width="100%" alt="Potato chip · rests"></a><br>Lifted and lost. The assumed damage load was exceeded.<br><a href="media/household/brittle/potato-chip-rests.gif">Full GIF (21.68 s)</a> · <a href="docs/figures/timelines/household/brittle/potato-chip-rests.png">Timeline</a></td>
</tr>
</table>

![Peak hand and support loads per chip trial](docs/graphs/household/chip-forces.png)

## Videos

Each preview plays right here in the page; click one to open the full video (MP4, 960×720).

**Pick up, carry and put down**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/pick-place-box.mp4"><img src="media/previews/pick-place-box.gif" width="100%" alt="pick-place-box"></a><br><sub>Box 45 mm, firm class: pick, carry, put down<br><a href="media/videos/pick-place-box.mp4">pick-place-box.mp4</a> · <a href="docs/figures/timelines/pick-place-box.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pick-place-cylinder.mp4"><img src="media/previews/pick-place-cylinder.gif" width="100%" alt="pick-place-cylinder"></a><br><sub>Cylinder Ø45 mm, firm class<br><a href="media/videos/pick-place-cylinder.mp4">pick-place-cylinder.mp4</a> · <a href="docs/figures/timelines/pick-place-cylinder.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pick-place-sphere.mp4"><img src="media/previews/pick-place-sphere.gif" width="100%" alt="pick-place-sphere"></a><br><sub>Ball Ø55 mm, gentle class<br><a href="media/videos/pick-place-sphere.mp4">pick-place-sphere.mp4</a> · <a href="docs/figures/timelines/pick-place-sphere.png">timeline</a></sub></td>
</tr>
</table>

**Fault scenarios**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-nominal.mp4"><img src="media/previews/scenario-nominal.gif" width="100%" alt="scenario-nominal"></a><br><sub>Fault scenarios: normal run<br><a href="media/videos/scenario-nominal.mp4">scenario-nominal.mp4</a> · <a href="docs/figures/timelines/scenario-nominal.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-empty-grasp.mp4"><img src="media/previews/scenario-empty-grasp.gif" width="100%" alt="scenario-empty-grasp"></a><br><sub>Object taken out of reach before the grasp: closes on nothing, one recovery, stops<br><a href="media/videos/scenario-empty-grasp.mp4">scenario-empty-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-empty-grasp.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-moved-before-grasp.mp4"><img src="media/previews/scenario-moved-before-grasp.gif" width="100%" alt="scenario-moved-before-grasp"></a><br><sub>Object moved on the table before the grasp: looks again and picks it there<br><a href="media/videos/scenario-moved-before-grasp.mp4">scenario-moved-before-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-moved-before-grasp.png">timeline</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-heavy.mp4"><img src="media/previews/scenario-heavy.gif" width="100%" alt="scenario-heavy"></a><br><sub>0.8 kg box: raises the force from the measured weight, puts it down, does not carry it<br><a href="media/videos/scenario-heavy.mp4">scenario-heavy.mp4</a> · <a href="docs/figures/timelines/scenario-heavy.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-lost-in-carry.mp4"><img src="media/previews/scenario-lost-in-carry.gif" width="100%" alt="scenario-lost-in-carry"></a><br><sub>Object taken from the hand during the carry: notices, releases, picks it again<br><a href="media/videos/scenario-lost-in-carry.mp4">scenario-lost-in-carry.mp4</a> · <a href="docs/figures/timelines/scenario-lost-in-carry.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-thermal-in-carry.mp4"><img src="media/previews/scenario-thermal-in-carry.gif" width="100%" alt="scenario-thermal-in-carry"></a><br><sub>Joint at 86 °C during the carry: puts the object down, releases, stops<br><a href="media/videos/scenario-thermal-in-carry.mp4">scenario-thermal-in-carry.mp4</a> · <a href="docs/figures/timelines/scenario-thermal-in-carry.png">timeline</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-hot-before-grasp.mp4"><img src="media/previews/scenario-hot-before-grasp.gif" width="100%" alt="scenario-hot-before-grasp"></a><br><sub>81 °C before the grasp: does not grasp<br><a href="media/videos/scenario-hot-before-grasp.mp4">scenario-hot-before-grasp.mp4</a> · <a href="docs/figures/timelines/scenario-hot-before-grasp.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-policy-dies.mp4"><img src="media/previews/scenario-policy-dies.gif" width="100%" alt="scenario-policy-dies"></a><br><sub>The approach commander stops sending: targets frozen after 80 ms, safe stop after 300 ms<br><a href="media/videos/scenario-policy-dies.mp4">scenario-policy-dies.mp4</a> · <a href="docs/figures/timelines/scenario-policy-dies.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-no-support.mp4"><img src="media/previews/scenario-no-support.gif" width="100%" alt="scenario-no-support"></a><br><sub>Place spot off the table: support not felt, holds the object and calls the operator<br><a href="media/videos/scenario-no-support.mp4">scenario-no-support.mp4</a> · <a href="docs/figures/timelines/scenario-no-support.png">timeline</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/scenario-device-fault.mp4"><img src="media/previews/scenario-device-fault.gif" width="100%" alt="scenario-device-fault"></a><br><sub>Device fault during the carry: emergency stop (motors off, the object falls)<br><a href="media/videos/scenario-device-fault.mp4">scenario-device-fault.mp4</a> · <a href="docs/figures/timelines/scenario-device-fault.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/scenario-bad-perception.mp4"><img src="media/previews/scenario-bad-perception.gif" width="100%" alt="scenario-bad-perception"></a><br><sub>Camera captures fail repeatedly: stops without moving<br><a href="media/videos/scenario-bad-perception.mp4">scenario-bad-perception.mp4</a> · <a href="docs/figures/timelines/scenario-bad-perception.png">timeline</a></sub></td>
<td width="33%"></td>
</tr>
</table>

**Fragile and small objects**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/grasp-egg.mp4"><img src="media/previews/grasp-egg.gif" width="100%" alt="grasp-egg"></a><br><sub>Egg, gentle class, friction 0.7<br><a href="media/videos/grasp-egg.mp4">grasp-egg.mp4</a> · <a href="docs/figures/timelines/grasp-egg.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-bulb.mp4"><img src="media/previews/grasp-bulb.gif" width="100%" alt="grasp-bulb"></a><br><sub>Light bulb, gentle class, friction 0.7<br><a href="media/videos/grasp-bulb.mp4">grasp-bulb.mp4</a> · <a href="docs/figures/timelines/grasp-bulb.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-strawberry.mp4"><img src="media/previews/grasp-strawberry.gif" width="100%" alt="grasp-strawberry"></a><br><sub>Strawberry, gentle class, friction 0.7<br><a href="media/videos/grasp-strawberry.mp4">grasp-strawberry.mp4</a> · <a href="docs/figures/timelines/grasp-strawberry.png">timeline</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/grasp-grape.mp4"><img src="media/previews/grasp-grape.gif" width="100%" alt="grasp-grape"></a><br><sub>Grape, gentle class, friction 1.0 (dropped once during the carry, picked again)<br><a href="media/videos/grasp-grape.mp4">grasp-grape.mp4</a> · <a href="docs/figures/timelines/grasp-grape.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-chopstick-round.mp4"><img src="media/previews/grasp-chopstick-round.gif" width="100%" alt="grasp-chopstick-round"></a><br><sub>Round chopstick (Ø6 mm) on two rests, put on two other rests<br><a href="media/videos/grasp-chopstick-round.mp4">grasp-chopstick-round.mp4</a> · <a href="docs/figures/timelines/grasp-chopstick-round.png">timeline</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/grasp-chopstick-square.mp4"><img src="media/previews/grasp-chopstick-square.gif" width="100%" alt="grasp-chopstick-square"></a><br><sub>Square chopstick (7 mm) on rests<br><a href="media/videos/grasp-chopstick-square.mp4">grasp-chopstick-square.mp4</a> · <a href="docs/figures/timelines/grasp-chopstick-square.png">timeline</a></sub></td>
</tr>
</table>

**In-hand manipulation (palm up)**

<table>
<tr>
<td width="33%" valign="top"><a href="media/videos/coin-flip.mp4"><img src="media/previews/coin-flip.gif" width="100%" alt="coin-flip"></a><br><sub>Coin flip with the thumb: rises 83 mm and turns over twice (slow motion)<br><a href="media/videos/coin-flip.mp4">coin-flip.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/coin-flip-speed-limited.mp4"><img src="media/previews/coin-flip-speed-limited.gif" width="100%" alt="coin-flip-speed-limited"></a><br><sub>A motion searched with the thumb limited to 15 rad/s: rises 86 mm, turns over 2 times<br><a href="media/videos/coin-flip-speed-limited.mp4">coin-flip-speed-limited.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/coin-flick-first-search.mp4"><img src="media/previews/coin-flick-first-search.gif" width="100%" alt="coin-flick-first-search"></a><br><sub>First search result: rises 239 mm but never turns over (spins and wobbles)<br><a href="media/videos/coin-flick-first-search.mp4">coin-flick-first-search.mp4</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/coin-flick-first-search-limited.mp4"><img src="media/previews/coin-flick-first-search-limited.gif" width="100%" alt="coin-flick-first-search-limited"></a><br><sub>The first search method again, with the thumb limited to 15 rad/s (a separately found motion)<br><a href="media/videos/coin-flick-first-search-limited.mp4">coin-flick-first-search-limited.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/baoding-open-loop.mp4"><img src="media/previews/baoding-open-loop.gif" width="100%" alt="baoding-open-loop"></a><br><sub>Two balls, open-loop motion: 499° from one exact start (balls tossed)<br><a href="media/videos/baoding-open-loop.mp4">baoding-open-loop.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/baoding-open-loop-alternative.mp4"><img src="media/previews/baoding-open-loop-alternative.gif" width="100%" alt="baoding-open-loop-alternative"></a><br><sub>Two balls, an alternative open-loop motion: 301° from the exact start; 1 of 10 shifted starts made more than a full turn with both balls kept (732°)<br><a href="media/videos/baoding-open-loop-alternative.mp4">baoding-open-loop-alternative.mp4</a></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><a href="media/videos/baoding-feedback-mpc.mp4"><img src="media/previews/baoding-feedback-mpc.gif" width="100%" alt="baoding-feedback-mpc"></a><br><sub>Two balls, feedback control: rolls without tossing, stalls near 150°<br><a href="media/videos/baoding-feedback-mpc.mp4">baoding-feedback-mpc.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pencil-palm-spin.mp4"><img src="media/previews/pencil-palm-spin.gif" width="100%" alt="pencil-palm-spin"></a><br><sub>Pencil on the palm: turns 36° and stops<br><a href="media/videos/pencil-palm-spin.mp4">pencil-palm-spin.mp4</a></sub></td>
<td width="33%" valign="top"><a href="media/videos/pencil-roll.mp4"><img src="media/previews/pencil-roll.gif" width="100%" alt="pencil-roll"></a><br><sub>Pencil rolled between thumb and fingers: about 140°, then ejected<br><a href="media/videos/pencil-roll.mp4">pencil-roll.mp4</a></sub></td>
</tr>
</table>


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
| Damage limits [6, 7] — I. Křivánek, L. Máchal, L. Tunka, Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 2016 (egg rupture force); V. Rajendran S et al., arXiv:2207.12552, 2022 (strawberry gripping force) | reference values for the assumed damage limits | `handctl/tools/run_episode.py`, [extra tasks](docs/extra-tasks.md) §6 |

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
6. I. Křivánek, L. Máchal, L. Tunka. *The Effect of Hen Breeds on the Egg Response to the Non Destructive Impact.*
   Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 1191–1198, 2016.
   [doi:10.11118/actaun201664041191](https://doi.org/10.11118/actaun201664041191)
7. V. Rajendran S et al. *Peduncle Gripping and Cutting Force for Strawberry Harvesting Robotic End-effector
   Design.* arXiv:2207.12552, 2022. [arXiv](https://arxiv.org/abs/2207.12552) (we use its citation of Dimeas et al., 2013,
    for the force a strawberry takes without bruising)

### Attribution

- The hand in every picture and video of this repository is the Wuji Hand 2.2 simulation model from Wuji Technology's
  wuji-description [5] (MIT License, © 2025 Wuji Technology), used as a temporary stand-in for our own hand. The
  model files are not included here.
- The notes in [docs/notes/grit/](docs/notes/grit/) describe the GRIT code release [1] (MIT License, © 2026 juju0111):
  file names, configuration values and line references. No GRIT code is included in `handctl/`.
- The simulation runs on MuJoCo 4.0.1 (Apache License 2.0).
- The license texts of [1] and [5] are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All results, graphs,
  diagrams and videos were produced in this project.

## Limitations

- Simulation only. Stiffness, friction and torque caps come from the manufacturer's simulation model; the joint
  friction (0.003 N·m) was added by us. The pad–object friction of the real hand is unknown and decides most results.
- No learned policy yet: approach and grasp are scripted. No arm model: a wrist pose servo stands in for the arm.
- The vision checks are answered by the simulation from object positions (with noise and 30 % unanswered checks in
  rough conditions), not by a camera.
- Objects are rigid; squeezing and bruising of soft fruit are not modelled.
  The household benchmark adds compression along the grasp axis for the sponge and tissue, and bending joints for the cable.
- The in-hand results hold for exact start conditions in simulation; none is ready for a real hand.
- Most in-hand records (two balls, pencil, the first coin search) were made with the hand–object friction at the
  pads' 1.0, because MuJoCo uses the larger friction of two touching bodies; only the coin flip and the feedback
  control's model-mismatch runs apply the object's own friction to the hand. With the balls' friction really applied,
  the open-loop ball motion gives 469° at 0.8 and 293° at 1.0 (measurement review).
- The code was reviewed independently three times (the first implementation, the extra tasks, the fixes from that
  review) and the in-hand measurements once; the fixes made after the last review have not been reviewed again.

## Authors

Dong-Gi Lee, Kyung-Bo Kim
