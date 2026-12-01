# 05. Extra Task Tests — Picking Up Fragile Objects and In-Hand Manipulation

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the Wuji Hand 2.2 format: the left hand's joint layout, actuator limits and the manufacturer's simulation model. Where this document names Wuji, it refers to that reference hand and its documentation.

Written 2026-12-02. **These are tests in simulation only (MuJoCo, the manufacturer's left-hand 2.2 model, one hand, no arm). They were never run on a real hand.**

Eight tasks were requested. With the palm facing up: (1) roll two balls in the hand, (2) spin a pencil, (3) flick a coin; and pick up (4) chopsticks, (5) a light bulb, (6) an egg, (7) a grape, (8) a strawberry. "Picking up chopsticks" was read as **picking up one chopstick and moving it** (not picking up something else with chopsticks).

The five picking tasks (4–8) were tested with the control stack already built (`architecture.md`, `design.md`). The three in-hand manipulation tasks (1–3) are outside the scope of that stack (the stack only does "grasp, carry and put down"), so the finger motions were found by searching in simulation.

## 1. Results at a glance

| Task | Verdict | Key numbers | Conditions and limits |
|---|---|---|---|
| Light bulb pick-up | Works (fingertip friction 0.7 or higher) | With the gentle class, 10 of 10 at friction 0.7 and 1.0, 8 of 10 at 0.5 | One fingertip applied at most 2.5 N |
| Egg pick-up | Works (fingertip friction 0.7 or higher) | 10 of 10 at friction 0.7 and 1.0, 2 of 10 at 0.5 | One fingertip applied at most 2.2 N. The force at which an egg breaks between plates is measured at 38–57 N (section 6) |
| Strawberry pick-up | Works (fingertip friction 0.7 or higher) | 10 of 10 at friction 0.7 and 1.0, 1 of 10 at 0.5 | One fingertip applied at most 1.6 N |
| Grape pick-up | Not reliable even at friction 1.0 | 1 of 10 at friction 1.0, 0 of 10 at 0.7 and 0.5 | The table keeps the fingertips from getting under the widest part of the grape. At friction 1.0, 9 of 10 reached the end, but 8 of those dropped the grape once during the carry and picked it up again |
| Chopstick pick-up | Works when it rests on supports. Does not work when it lies directly on the table | A chopstick across 15 mm high rests. Round: 10 of 10 at friction 0.5, 0.7 and 1.0. Square: 10 of 10 at friction 0.5, 0.7 and 1.0 | A 6 mm chopstick lying directly on the table cannot be reached from underneath by the fingertips, so the planner refuses it as "cannot be grasped" before moving |
| Coin flick | Works under one condition. Under perturbation, half or fewer | Flicked by the thumb it rises 83 mm and turns over 2 times | With start position ±1.5 mm and friction 0.3–0.8, only 9 of 21 succeed. It cannot catch the falling coin. The thumb joint must turn at 20 rad/s |
| Two-ball rolling | Does not work | Open loop (not looking at the object position) turns 499° under one condition only (0 of 10 when the start is moved by 3 mm). Feedback control that reads the ball positions rolls the balls without throwing them, but stops at 151° | Even the feedback control keeps the balls in the hand for 20 s in only 5 of 10 runs with a perturbed start. It never completed one turn (360°) by rolling |
| Pencil spinning | Does not work | On the palm it turns 36° and stops. Rolled between thumb and fingers it rolls about 140° and then is flung out | Far short of one turn (360°) |

- For the picking tasks the numbers are **the number of times the object was carried and placed without ever being dropped**. Cases that dropped and re-grasped are counted separately in section 3.
- **Friction** is the sliding friction coefficient between fingertip and object. The friction of a real fingertip is not known, so tests were split over three values, 0.5 / 0.7 / 1.0. Each cell has 10 trials, and in each trial the object position (±10 mm), orientation, mass (±15 %) and friction (±10 %) were randomized.
- **Force classes**: the gentle class (GENTLE) grasps with a target of 0.5 N per finger, the firm class (FIRM) with 1.0 N.
- A success is counted only if all of the following hold: it ran to the end. The object was placed within 3 cm of the put-down spot. The object did not touch the table or the rest during the carry. After the hand started to open, the object settled by 3 mm or less (6 mm or less if it was touching the rest at that moment). The force did not exceed the assumed damage limit.
- The locations of videos and figures are in section 8.

## 2. What to know first — measurement defects found and fixed during these tests

During these tests we found and fixed six defects in the **evaluation method itself**. The first and second also affect the numbers of the basic-shape evaluation reported earlier (box, cylinder, ball, 60/60 and so on). The re-measured values are in section 5.

1. **The friction given to the object was not actually applied.** MuJoCo uses the larger of the friction coefficients of the two touching shapes. The fingertip was 1.0, so the value given to the object (0.5–0.8) and the friction randomized per trial never reached the hand–object contact. The "friction randomized 0.6–1.0" in the earlier evaluation was in fact always 1.0. Now, in the picking tests, the object's sliding friction applies to all of its contacts.
2. **The maximum contact force was counted at half.** When one fingertip touched the object at two points, only the larger of the two was counted (where 0.42 N was recorded, the actual value was 0.84 N). Now the total force given by one fingertip (one segment of the hand) is counted, and it is measured at every physics step.
3. **Dropped objects were counted as successes.** Only the position of the object after release was checked, so a chopstick released 5 mm above the rest and dropped was recorded as a success. Now, if the object settles by more than 3 mm after the hand starts to open, it is a failure (up to 6 mm is allowed if it was touching the rest at that moment). An object touching the table or the rest during the carry is also counted as a failure. The force with which the rest pushes the object is also recorded.
4. **The weight told to the robot was always correct.** When the mass was changed per trial, the weight told to the planner was changed with it. Now the weight told is fixed and only the actual mass changes.
5. **The vision check "is it held in the hand?" read values inside the simulator.** The contact force between fingers and object and whether the object touches the table are values a camera cannot see. Now only positions are used (did the object rise with the hand, is it near the hand). Under rough conditions, 30 % of the questions are answered "don't know" while grasping.
6. **An object dropped near the end of the carry was counted as a success.** A light object watched only by vision (the grape) is judged lost only after two consecutive "absent" answers; if it fell within the last 0.4 s of the carry, the carry ended before that, and the hand went down over the grape lying below and "put it down". The grape had fallen near the put-down spot, so the evaluation also counted it as a success. Now there is one more check before put-down, and the evaluation separately looks at whether the object touched the table during the carry. Because of this, the grape result changed from "10 of 10 at friction 1.0" to the value in the table below.

Items 1 and 2 were found by me, items 3–5 by the first independent reviewer, and item 6 by the second independent reviewer (section 7).

## 3. Picking tasks

### 3.1 Method

The order is the same as in the existing stack. Perceive the object, plan the grasp posture, descend from above with the palm toward the object and grasp, lift 1 cm to check (test lift), lift, carry about 20 cm sideways and put it down.

| Object | Simulation model | Mass | Assumed damage limit |
|---|---|---|---|
| Light bulb | 60 mm diameter glass sphere + 27 mm diameter base, standing on the base. Perception is told the glass sphere is a "ball" | 45 g | 10 N (no basis) |
| Egg | 57 × 43 × 43 mm ellipsoid, lying on its side | 58 g | 20 N |
| Grape | 22 mm diameter ball | 7 g | 5 N (no basis) |
| Strawberry | 38 × 30 × 30 mm ellipsoid, lying on its side | 18 g | 5 N |
| Chopstick (round) | 6 mm diameter, 230 mm long rod. Both ends rest on 15 mm high rests, and it is put down on other rests of the same height | 8 g | – |
| Chopstick (square) | 7 × 7 mm, 230 mm long. Same rests as above | 10 g | – |
| Chopstick (directly on the table) | A 6 mm diameter rod lying on the table | 8 g | – |

All objects are rigid bodies. They do not deform like a real grape or strawberry. So we can say "the force was below the limit", but we cannot say "it was not bruised".

### 3.2 Number of successes by friction and force class

Gentle class (GENTLE, target 0.5 N per finger):

| Object | Friction 0.5 | Friction 0.7 | Friction 1.0 |
|---|---|---|---|
| Light bulb | 8 / 10 | 10 / 10 | 10 / 10 |
| Egg | 2 / 10 | 10 / 10 | 10 / 10 |
| Grape | 0 / 10 | 0 / 10 | 9 / 10 (8 of them dropped and re-grasped) |
| Strawberry | 1 / 10 | 10 / 10 | 10 / 10 |
| Chopstick (round, on rests) | 10 / 10 | 10 / 10 | 10 / 10 |
| Chopstick (square, on rests) | 10 / 10 | 10 / 10 | 10 / 10 |

Firm class (FIRM, target 1.0 N per finger):

| Object | Friction 0.5 | Friction 0.7 | Friction 1.0 |
|---|---|---|---|
| Light bulb | 3 / 10 (1 of them dropped and re-grasped) | 6 / 10 | 10 / 10 |
| Egg | 1 / 10 (1 of them dropped and re-grasped) | 10 / 10 | 10 / 10 |
| Grape | 0 / 10 | 0 / 10 | 0 / 10 |
| Strawberry | 0 / 10 | 10 / 10 | 10 / 10 |
| Chopstick (round, on rests) | 10 / 10 | 10 / 10 | 10 / 10 |
| Chopstick (square, on rests) | 10 / 10 | 10 / 10 | 10 / 10 |

How to read them.

- **Some of the counted successes were not put down cleanly.** One trial of the bulb at the firm class and friction 0.5 (4.3 mm) and the 10 trials of the square chopstick at the firm class and friction 0.5 (3.7–3.9 mm): the hand opened while the object was tilted and touching the rest on one side only, and the rest of the object settled by that amount. They touched the rest and were 6 mm or less, so they were counted as successes.
- The numbers in the tables are the number of times the run reached the end and met the success criteria. The number in parentheses is how many of those dropped the object once and finished after re-grasping; for a fragile object that must be treated as a failure.
- **At friction 0.7 or higher, everything except the grape is held with a gentle force.** At friction 0.5, the round objects (egg, strawberry) mostly slip out.
- **Squeezing harder does not help.** For the bulb and the grape, the firm class is worse than the gentle class. If the fingertips press above the widest part of the object, the pressing force pushes the object downward, so pressing harder pushes it out harder.
- **The grape is not reliable even at friction 1.0.** 9 of 10 runs reached the end, but 8 of them dropped the grape during the carry and finished after re-grasping, and only 1 never dropped it. At friction 0.7 or lower it cannot even be lifted. The widest part of a 22 mm diameter grape is 11 mm above the table. The fingertips go down only to 5 mm above the table, and the flat part where the rounded fingertip ends face each other is about 13 mm above the tip end. So the grape is always touched by the rounded part of the fingertip, above the widest part (the contact surface was measured to be tilted 18–28°). If friction cannot overcome that tilt, it slips out.
- **Chopsticks on rests work over the whole friction range tested.** The rests let the fingertips go under the chopstick (the contact point is 8 mm below the chopstick's center), so the chopstick sits deep between the fingertips.

### 3.3 Why the failures happened

| Object | Force class | Friction | Success | Reason for failure (count) |
|---|---|---|---|---|
| Light bulb | GENTLE | 0.5 | 8 / 10 | Lost during carry (weight vanished) 2 |
| Light bulb | FIRM | 0.5 | 3 / 10 | Object did not follow in the test lift 7 |
| Light bulb | FIRM | 0.7 | 6 / 10 | Left its place after release 4 |
| Egg | GENTLE | 0.5 | 2 / 10 | Lost during lift or carry 4, object did not follow in the test lift 3, lost during carry (weight vanished) 1 |
| Egg | FIRM | 0.5 | 1 / 10 | Lost during lift or carry 5, object did not follow in the test lift 4 |
| Grape | GENTLE | 0.5 | 0 / 10 | Object did not follow in the test lift 10 |
| Grape | GENTLE | 0.7 | 0 / 10 | Object did not follow in the test lift 9, lost during carry (vision) 1 |
| Grape | GENTLE | 1.0 | 9 / 10 | Lost during carry (vision) 1 |
| Grape | FIRM | 0.5 | 0 / 10 | Object did not follow in the test lift 9, lost during carry (vision) 1 |
| Grape | FIRM | 0.7 | 0 / 10 | Lost during lift or carry 6, lost during carry (vision) 4 |
| Grape | FIRM | 1.0 | 0 / 10 | Lost during carry (vision) 7, lost during lift or carry 3 |
| Strawberry | GENTLE | 0.5 | 1 / 10 | Lost during lift or carry 7, object did not follow in the test lift 2 |
| Strawberry | FIRM | 0.5 | 0 / 10 | Lost during lift or carry 6, object did not follow in the test lift 4 |

- "Object did not follow in the test lift" is a safe failure. The object slipped out of the fingertips during the 1 cm lift, and it either never left the table or settled back within 1 cm. The hand backs off and tries again, and if no method is left, it stops and calls a person.
- **The three kinds of "lost" (lost during lift or carry, weight vanished, vision) are unsafe failures.** The object passed the test lift, then fell while being lifted or carried (from a height of 1–11 cm). The hand notices and stops, but an egg or a bulb would already be broken. For the egg, strawberry and bulb, such failures were 25 of 60 at friction 0.5, 0 of 60 at friction 0.7 and 0 of 60 at friction 1.0 (both force classes combined).
- Whether the counted successes also include drops was counted separately (did the object touch the table or the rest during the carry). Of the 140 successes in the gentle class, 8 (grape at friction 1.0, 8 times) dropped once and finished after re-grasping. Of the 120 successes in the firm class, 2 (bulb at friction 0.5, 1; egg at friction 0.5, 1) dropped once and finished after re-grasping. For a fragile object a re-grasp finish is still a failure.
- The simulated "force with which the rest pushed the object" does not measure the impact of a fall reliably (the contact is computed softly). So even though 0 of 360 trials were recorded as exceeding the damage limit, the "lost" cases above should be treated as damage.

### 3.4 How much force it took

Measured in the gentle class at the lowest friction at which all 10 trials succeeded without a single drop (the grape has no such friction, so only the clean trials at its best friction were used).

| Object | Condition | Grasp type | Maximum force by one fingertip [N] mean (max) | Thumb / per finger during carry [N] | Maximum force with which the rest pushed the object [N] mean (max) | Height lifted at release [mm] mean (max) | Time [s] |
|---|---|---|---|---|---|---|---|
| Light bulb | friction 0.7, 10 clean runs | four-finger wrap | 2.13 (2.19) | 1.29 / 0.45 | 3.14 (3.39) | 0.4 (0.4) | 13.2 |
| Egg | friction 0.7, 10 clean runs | four-finger wrap | 2.08 (2.13) | 1.19 / 0.42 | 3.23 (3.37) | -0.2 (-0.2) | 14.3 |
| Grape | friction 1.0, 1 clean run | fingertip pinch | 0.76 (0.76) | 0.26 / 0.14 | 1.07 (1.07) | -1.4 (-1.4) | 14.4 |
| Strawberry | friction 0.7, 10 clean runs | fingertip pinch | 1.39 (1.48) | 0.79 / 0.40 | 2.02 (2.17) | -0.9 (-0.7) | 14.7 |
| Chopstick (round, on rests) | friction 0.5, 10 clean runs | fingertip pinch | 1.28 (1.31) | 0.71 / 0.36 | 1.66 (1.71) | -0.5 (-0.5) | 14.2 |
| Chopstick (square, on rests) | friction 0.5, 10 clean runs | fingertip pinch | 1.55 (1.59) | 0.86 / 0.42 | 0.40 (0.44) | 2.0 (2.2) | 14.0 |

- The force one fingertip applied to the object was at most 2.5 N over all gentle-class trials. The largest moment is not during the carry but when closing and checking contact. Including the firm class, the maximum is 6.2 N.
- The largest force with which the rest pushed the object occurs at put-down. The object is pressed into the table until the arm's force estimate notices the contact with the rest (about 3 N for egg and bulb; 1.3–1.4 N while holding).
- A negative "height lifted at release" means the object rose slightly after release (as the pressing fingers moved away).

### 3.5 Rough conditions

These are conditions in which the values the regulator knows are deliberately wrong and noise is added: joint stiffness +25 %, joint friction −30 %, gravity model 85 %, encoder noise 0.5 mrad, arm force estimate noise 0.08 N, object position error 3 mm, object size error 5 %, table height error 2 mm, 30 % of the vision questions unanswered while grasping. Gentle class, friction is the value assumed for each object (±20 %).

| Object | Object friction (assumed) | Success | Maximum fingertip force [N] mean (max) | Mean number of recoveries | Reason for failure (count) |
|---|---|---|---|---|---|
| Light bulb | 0.5 | 5 / 10 | 1.89 (2.19) | 1.5 | Object did not follow in the test lift 3, lost during carry (weight vanished) 2 |
| Egg | 0.6 | 7 / 10 | 2.08 (2.18) | 1.1 | Object did not follow in the test lift 2, lost during lift or carry 1 |
| Grape | 0.5 | 0 / 10 | 1.00 (1.25) | 1.4 | Object did not follow in the test lift 6, lost during lift or carry 4 |
| Strawberry | 0.6 | 7 / 10 | 1.31 (1.49) | 0.6 | Lost during lift or carry 2, object did not follow in the test lift 1 |
| Chopstick (round, on rests) | 0.6 | 9 / 10 | 1.40 (1.62) | 0.1 | Lost during carry (vision) 1 |
| Chopstick (square, on rests) | 0.6 | 10 / 10 | 1.60 (1.68) | 0.0 | – |
| Chopstick (directly on the table) | 0.6 | 0 / 10 | 0.00 (0.00) | 0.0 | No grasp plan 10 |

Friction is assumed low at 0.5–0.6 and noise is added on top, so these fall between the friction 0.5 and friction 0.7 columns of section 3.2. The chopsticks work almost always under this condition too. Of the 38 counted successes, 4 (bulb 2, egg 1, strawberry 1) dropped once and finished after re-grasping.

### 3.6 Notes per object

- **Light bulb**: the widest part of the glass sphere (67 mm above the table) is wrapped by the thumb and three fingers. The heavy base hangs down, so it is stable. At friction 0.5 some were lost during the carry. If it is gripped hard in the firm class, the bulb put down falls over (lying down, 56 mm off) or is pushed 35–38 mm while standing, which counts as "left its place" (30 mm allowed).
- **Egg**: at first the fingertips were planned to float 12 mm above the table, so the pads pressed 7 mm above the widest part of the egg. At the real friction of 0.6 it was 0 of 6. With the fingertip clearance reduced to 5 mm so that the widest part is gripped, it became 6 of 6.
- **Strawberry**: gripped by fingertip pinch. After changing it to seat the strawberry as deep as possible in the fingertips, all 10 succeeded at friction 0.7.
- **Grape**: as written in section 3.2, this is close to the limit of this hand and this approach (descending from above and picking with the fingertips). A person pushes the fingertips against the table and slides them in, or rolls the grape to pick it up. This stack has no such motion.
- **Chopstick**: at first it was 0 of 10. There were two causes, and both were fixed. (a) The 6 mm chopstick is almost the same as the fully closed width of the fingertip pinch posture (3.9 mm), so closing did not build force → the closing target is placed at least 12 mm inside the object surface. (b) The rounded fingertip ends touched above the widest part of the chopstick, so the grasping force pushed the chopstick down (contact surface tilt of 22–35° was measured) → the hand goes lower so the chopstick sits 8 mm up between the fingertips (the tilt dropped to 4–15°). While gripped and carried, the chopstick turns about 12° (because one thumb point and two finger points are misaligned). So the rests were made generously wide, 60 mm.
- **Chopstick directly on the table**: the fingertips cannot get under the chopstick. The planner refuses before moving (10 of 10). It also refuses when the rest is lower than 9 mm.

### 3.7 What was put into the design because of this task

The same content is in `design.md` section F.7.

| What | Why |
|---|---|
| A fingertip pinch posture (code name `tips`) was newly made: it picks with the thumb tip and the index and middle fingertips | The two existing postures grasp at the center of the pad, but the thumb tip sits 17 mm lower than the pad and could not reach low objects |
| The clearance between fingertips and table was reduced from 12 mm to 5 mm | To grasp the widest part of low, round objects (egg: 0 of 6 → 6 of 6) |
| In fingertip pinch the object is seated up to 8 mm above the fingertip end (as far as the table allows) | The rounded fingertip end pushes the object down |
| For thin objects the closing target is at least 12 mm inside the surface | If no force builds, contact is not confirmed |
| Objects whose weight the arm cannot feel (below 0.4 N) are checked by vision. Whether it can feel is decided by the value measured in the test lift, not by the weight told | A 7 g grape that was lifted fine was judged "lost". There was also the opposite defect: an object that stayed on the table was passed |
| In the test lift, what is asked of vision is "did the object rise with the hand". It is decided by a majority of three questions, and if there is no answer it waits up to 1 s. If still none, it stops without raising the force | Fingers touching and being lifted are different things. A single answer is wrong about once in twenty because of noise |
| For an object watched by vision, whether it is near the hand is checked once more just before put-down | If it fell near the end of the carry, it was not noticed and the empty hand "put it down" |
| The lift also follows the acceleration limit of the force class | The lift is the first motion made with the object held |
| At the put-down spot too, the plan checks that the fingertips do not go below the table | When picking from a rest and putting down on the table, the fingertips touched first and dropped the object |
| When re-planning, a grasp type not yet tried is given. When stopping, what failed before is left in the record | Only "no grasp plan" remained and the real cause was not visible |

## 4. In-hand manipulation

### 4.1 Method

The hand is fixed in the air with the palm up. The object lies on the hand and only the fingers move. At first this was done in **open loop**. It does not look at where the object is and only replays a predetermined finger trajectory. The parameters of the trajectory (15–36 of them: period, amplitude, phase and so on) were found by a search that runs several hundred simulations and picks the best values. The stiffness, torque limits and friction of the hand model were not touched.

The measurement code of the three tasks was reviewed separately. That review showed that a few of the numbers first reported had been counted better than they were, so only the corrected values are written below.

### 4.2 Coin flick

A coin (24 mm diameter, 2 mm thick, 6 g, friction 0.5) is placed on the thumb tip, and the thumb flicks it.

| | The motion first found | The motion found again so that it turns over | The motion with thumb speed limited to 15 rad/s |
|---|---|---|---|
| Height reached | 239 mm | 83 mm | 86 mm |
| Number of turnovers | 0 (largest tilt angle 56°) | 2 turns (160°) | 2 turns (122°) |
| Where it landed | Table 0.40 m away | 50 mm from the start, landed on the hand and bounced | Table 0.26 m away |
| Peak thumb joint speed | 32.6 rad/s | 19.9 rad/s | 14.9 rad/s |
| When perturbed (start position ±1.5 mm, friction 0.3 / 0.5 / 0.8, 7 each) | – | 3 / 5 / 1 successes (9 of 21) | 0 / 0 / 3 successes (3 of 21) |

- The motion first found was reported as "turns 2.98 times", but that number summed the whole distance the orientation of the coin face moved, so it also counted wobble and precession. Measured again, the coin **never turned over** (it only wobbled while spinning like a top).
- So the measurement was changed to count only "the number of times the face went from facing up to facing down", and the motion was searched again. In the figure of this motion the coin is also seen standing on its edge and then turning over.
- The success criterion is "stays still for 0.5 s before the flick, rises 50 mm or more, and turns over one or more times before touching anything". Catching it is not in the criterion, and in fact no motion caught it.
- A position difference of 1.5 mm decides success or failure. It is hard to expect this repeatability on a real hand.

### 4.3 Two-ball rolling

Two balls of 32 mm diameter and 30 g are rotated around each other on the palm. What is measured is the angle through which the line joining the two balls turned in the palm plane.

**Open loop.** The motion found kept both balls in the hand for 20 s from the fixed start position and turned the line 499° (360° at 11.2 s). But

- rather than rolling the balls, it hits them hard with the index and middle fingers and pushes them away (the ball center rises up to 31 mm above the start height, as measured separately by the measurement review).
- If the start position is moved by 3 mm, 0 of 10 succeed.
- The result changes if the contact conditions change a little. When the sliding friction of the ball is actually applied to the hand contact (0.8), it is similar at 469°, but at 1.0 it reaches only 293°. In the setting where the torsional friction was also halved (the setting used in the review), one ball left the hand within 3 s.

So it is one trajectory that reproduces only at one start position and one set of contact conditions.

**Control that reads the ball positions (feedback).** Open loop corrects nothing. So we built a separate control (sampling-based model-predictive control, `../handctl/inhand/mpc.py` and `baoding_mpc.py`) that reads the positions of the two balls at every moment and picks finger targets from the better of 24 trajectories rolled out in advance in the simulator up to 0.5 s ahead, and applied it to the same task. The joint target speed was limited to 6 rad per second. The success criterion was also set strictly: for 20 s both balls stay in the hand, neither ball rises more than 10 mm above the height where it was placed (this is rolling, not throwing), and the line joining the two balls turns 360° or more in one direction.

| | Fixed start (1 run) | Start position ±3 mm (10 runs) | Start ±3 mm, with balls different from the model used for planning (10 runs) |
|---|---|---|---|
| Angle turned | 151° | 92–339° | 110–332° |
| Both balls in the hand for 20 s | Yes | 5 of 10 | 4 of 10 |
| Maximum rise above the placed height | 7.6 mm | 3.2–10.5 mm | 3.5–10.8 mm |
| Success under the strict criterion | No | 0 | 0 |

"Balls different from the model used for planning" means the real ball friction is drawn from 0.5–1.0 and the mass from 30 g ±20 %, and the controller is not told (the controller plans with ball–hand friction 1.0, ball–ball 0.8 and 30 g).

- The balls are not thrown but roll on the palm (rise of about 10 mm). This is better than open loop (up to 31 mm).
- But **it does not complete one turn.** From the fixed start it reaches 94° at 5 s and 145° at 10 s, and stays at 151° and 151° at 15 s and 20 s.
- The largest turn among the 20 perturbed-start runs is 339°. In 11 of the 20 runs the ball left the hand.
- Computing this control for 20 s of motion took about 6 minutes (about 17 times real time). It also assumes the ball positions are known without error and that the model used for planning equals the real one.
- Running for 60 s does not go further: it stays near 151° and one ball left the hand at 39 s.

What blocks it (what the author read from the scenes and records, and I also confirmed in the scene that after 11 s the two balls and the fingers stay in the same place): the palm is flat and hard and the wrist is fixed, so there is nothing that pushes a ball lying on the palm toward the thumb. The palm cannot be tilted, and the thumb pushes the ball only toward the little finger. At that spot no finger motion within 0.5 s raised the score (the scores of the 24 samples were almost the same). It is not because of torque limits or speed limits. The author's guess is that it would work if the wrist could tilt or the palm were concave, but this was not confirmed.

### 4.4 Pencil spinning

Two things were tried with a pencil (8 mm diameter, 120–150 mm long, 6 g).

- **Spinning on the palm** (around the axis perpendicular to the palm): it turns 36° in 10 s and stops. Running for 60 s still gives 36°. It does not drop it (all 10 perturbed runs). In the figure, the pencil returns to a posture lying parallel to the line of the finger bases and gets caught there. The fixed periodic motion has a direction in which the pencil rests stably, and once it returns there, the fingers spin idly. The thumb does not touch the pencil.
- **Rolling between thumb and fingers** (around the pencil's own axis): in one movement it rolls about 140° and is flung out. Of that, only 31–47° was rolled while the thumb and fingers were touching at the same time. One full turn needs the thumb to move about 25 mm relative to the fingers, but in this grasp posture the room to move runs out before that. One motion found was counted as "828° rotation", but that was the pencil flung out of the hand and spinning in the air (the author stated this, and it was not counted as a success).

To turn it one full turn, one needs a fulcrum that holds the pencil at one point (for example pressing with the thumb) and feedback that sets the moment the fingers strike according to the pencil's current angle. We think this will not be solved by running the search longer.

### 4.5 What a real hand would need in addition

These are things the simulation gave for free.

- The start position of the object repeats identically to 0.1 mm. All the open-loop motions rest on this.
- There is no limit on joint speed. The coin motion needs 20–33 rad/s and the ball motion 12 rad. We found no joint speed limit in the manufacturer's documents.
- Torque limits are kept exactly, and there is no backlash, tendon stretch or motor delay.
- Contact friction is constant. It does not wear or get wet.
- In the trials with feedback, the ball positions were known without error and the model used for planning was exactly the same as the real one.

## 5. Re-measuring the basic-shape evaluation — a correction of the earlier report

The basic-shape (box, cylinder, ball) numbers reported earlier on December 2 came out with the **hand–object friction always 1.0**, because of defect 1 in section 2. They were measured again after making the friction actually apply (0.6–1.0 per trial), including all the changes of this document, and with the success criterion made strict as in section 2.

| Condition | Box 45 mm | Cylinder 45 mm diameter | Ball 55 mm | Total | Value first reported |
|---|---|---|---|---|---|
| Normal (firm class) | 20 / 20 | 17 / 20 | 20 / 20 | 57 / 60 (95 %) | 60 / 60 |
| Rough conditions | 20 / 20 | 19 / 20 | 16 / 20 | 55 / 60 (92 %) | 57 / 60 |

- Failures in the normal condition: lost during lift or carry 2, timeout 1. Over the three force classes combined, the frictions of the failed trials were 0.66, 0.66, 0.68, 0.68, 0.76, 0.87.
- Failures in the rough condition: lost during lift or carry 3, object did not follow in the test lift 1, left its place after release 1. The rough condition became rougher this time (added table height error 2 mm, object size error 5 %, vision non-response 30 %).

| Force class | Force per finger during carry [N] mean (range) | Thumb [N] | Maximum during closing [N] | Completed | Completed as first reported |
|---|---|---|---|---|---|
| Gentle class (GENTLE) | 0.45 (0.41–0.49) | 1.15 | 1.01 (max 1.27) | 18 / 18 | 18 / 18 |
| Firm class (FIRM) | 0.73 (0.44–0.92) | 1.80 | 1.27 (max 1.83) | 57 / 60 | 60 / 60 |
| 2.5 times heavier object (POWER) | 0.88 (0.73–1.32) | 1.97 | 1.32 (max 1.86) | 15 / 18 | 18 / 18 |

- Failures with the 2.5 times heavier object: lost during lift or carry 1, lost during carry (weight vanished) 1, object did not follow in the test lift 1. When the heavy cylinder (a little over 0.25 kg) fell from the carry height, the impact on the rest was recorded as 38 N.
- The heavy box (a little over 0.2 kg) hangs tilted about 12° in the hand and, when put down, touches with a corner first and then tips over about 4 mm and lies flat. This is regarded as "released while touching the rest" and counted as a success.
- Of the counted successes, 4 of 57 in the normal condition and 2 of 55 in the rough condition dropped once during the lift or carry and finished after re-grasping. They were counted as successes because the shapes are rigid.
- The fault scenarios ended as designed in 11 of 11 (same as first reported).
- Failures are concentrated at low friction. Balls and cylinders near friction 0.6 slowly slip out between the fingers during the lift or carry (with the ball friction fixed at 0.6 and 6 runs, only 3–4 succeeded).

In summary, **the 60/60 first reported was the number for fingertip friction 1.0, and with friction really scattered over 0.6–1.0 it is 57 / 60 (95 %).** The tables in `design.md` F.1 and `../README.md` were also changed to this value.

## 6. Basis of the damage limits

The "assumed damage limit" in the tables is not a measured strength of these objects. It is a low proxy value, and the objects were computed as rigid bodies.

| Object | Assumed value | Basis found |
|---|---|---|
| Egg | 20 N | Force at which a hen's egg broke when pressed between two plates at 0.167 mm per second: the mean of four breeds is 38.0–45.0 N in the transverse direction and 41.6–56.5 N in the longitudinal direction (Křivánek et al., 2016). Another paper gives about 49 N (Simeonovová and Buchar, 2004). The assumed value is half of the lowest mean. It is a value pressed with plates, not with fingertips |
| Strawberry | 5 N | "The force with which a strawberry body can be gripped without bruising is below 10 N" (Dimeas et al. 2013 as cited by Rajendran et al. 2022; we checked the citation. We did not see the original paper). The assumed value is half of that |
| Grape | 5 N | We did not find a damage criterion in newtons. The same value as the strawberry was used arbitrarily |
| Light bulb | 10 N | Not found. An arbitrary value |

The maximum force one fingertip applied in the gentle class is in the table of section 3.4 (egg 2.2 N, strawberry 1.6 N). Taking the larger of the fingertip force and the rest force over all trials of both force classes, the maxima are bulb 9.8 N, egg 9.2 N, grape 2.9 N, strawberry 4.5 N. The bulb is close to the assumed limit of 10 N. These large values are rest forces when the object was pressed onto the table or fell at friction 0.5, and as written in section 3.3, the impact of a fall is not a reliable value.

Sources:
- Křivánek, Máchal, Tunka (2016), "The effect of hen breeds on the egg response to the non destructive impact", Acta Univ. Agric. Silvic. Mendelianae Brun. 64(4), 1191–1198. https://acta.mendelu.cz/pdfs/acu/2016/04/11.pdf
- Simeonovová, Buchar (2004), quasi-static compression of eggshells, same journal 52(5), 73–82. https://acta.mendelu.cz/pdfs/acu/2004/05/07.pdf
- Rajendran S, Parsa, Parsons, Ghalamzan Esfahani (2022), "Peduncle Gripping and Cutting Force for Strawberry Harvesting Robotic End-effector Design", arXiv:2207.12552. https://arxiv.org/abs/2207.12552

## 7. Independent reviews

- **First code review**: a reviewer who did not write this extension found 2 critical and 7 important issues. The worst was "a light object passes the test lift even if it never leaves the table". For each fix, a test that fails before the fix was written first.
- **Second code review**: a different reviewer tried to break those fixes again. It found 5 more important and 3 minor issues. The worst was "if a light object watched by vision falls near the end of the carry, it is not noticed, and the evaluation also counts it as a success". This was also fixed the same way. This reviewer separately computed the tables of this document from the records and compared them, and found no wrong numbers. Four sentences whose wording was stronger than the numbers were pointed out and corrected.
- **Review of the in-hand manipulation measurement**: it re-measured the numbers of the three tasks and read the measurement code. It showed that the coin had not turned over, that the pencil's "140° in the pinch" is really 31–47°, and that the "robustness" claim against friction changes was all invalid.
- All numbers in this document were obtained by re-running everything with the code fixed through the second review's findings. That code was not reviewed again. 193 tests pass.

## 8. Videos, figures, and how to re-run

| Task | Files |
|---|---|
| Egg, light bulb, grape, strawberry, chopsticks | Videos `../media/videos/grasp-egg.mp4`, `grasp-bulb.mp4`, `grasp-grape.mp4`, `grasp-strawberry.mp4`, `grasp-chopstick-round.mp4`, `grasp-chopstick-square.mp4`; scene sheets `figures/sheets/grasp-egg.png`, `grasp-bulb.png`, `grasp-grape.png`, `grasp-strawberry.png`, `grasp-chopstick-round.png`, `grasp-chopstick-square.png`. One run each, gentle class, friction 0.7 (1.0 for the grape). The grape video includes a scene where it drops during the carry and is picked up again |
| Coin | `../media/videos/coin-flip.mp4` (the motion that turns over, slow motion), `coin-flip-speed-limited.mp4`, `coin-flick-first-search.mp4` (the motion first found) |
| Two balls | `../media/videos/baoding-open-loop.mp4` (open loop), `baoding-feedback-mpc.mp4` (feedback) |
| Pencil | `../media/videos/pencil-palm-spin.mp4` (on the palm), `pencil-roll.mp4` (rolling) |
| Figures of the fingertip pinch posture | `figures/grasps/tips_*.png` |

```
python -m handctl.tools.run_episode --object egg --force-class GENTLE --mu 0.7 --video
python -m handctl.tools.eval_objects --mu 0.5 0.7 1.0 --classes GENTLE FIRM --trials 10     # table of section 3.2
python -m handctl.tools.eval_objects --rough                                               # table of section 3.5
python -m handctl.tools.eval_m1            # section 5, add --rough for the rough condition
python -m handctl.inhand.coin_flick --mode flip --eval
python -m handctl.inhand.baoding --eval
python -m handctl.inhand.baoding_mpc --eval
python -m handctl.inhand.pen_spin --eval          # --mode roll: rolling
python -m pytest tests
```

Evaluation records: `../results/small-objects-friction-sweep.json`, `../results/small-objects-rough.json`, `../results/basic-shapes.json`, `../results/basic-shapes-rough.json`, `../results/inhand/`. The tables of this document were made from these records by script.

## 9. Open problems

- **The friction of a real fingertip is not known.** Nearly all conclusions of this document depend on that value (at 0.7 or higher most things work, at 0.5 most do not). It is the first value to measure on a real hand.
- **If the object is lost during the carry, it falls.** Losses after passing the test lift (when friction is low) cannot be prevented in advance. The system is built to notice the loss, but by then the object has already fallen. Cases that reached the end without noticing are also counted as failures in the evaluation (whether the object touched the table during the carry is looked at separately).
- **Thin objects lying directly on the table** (chopsticks, coins) and **the grape at low friction** cannot be done by descending from above and picking. A motion that pushes the fingertips against the table and slides them in, or an approach that sets the height by the touch of the table, is needed.
- **The objects are rigid bodies.** The squashing and bruising of soft fruit was not computed.
- **The vision check** was changed to use positions only, but it is still an answer made by the simulation. We do not know how well a real camera can answer "did the object rise" when the hand occludes the object.
- **In-hand manipulation** is not at a level that can be moved to a real hand for any of the three tasks. It needs sensing that measures the object's position and contacts (tactile, camera) and control that uses it.
- The code fixed after the second review was not reviewed again. So far every fix has been followed by new defects found in the next review.
