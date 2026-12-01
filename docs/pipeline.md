# 03. Pipeline — Execution · Training · Calibration · Data · Evaluation

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the Wuji Hand 2.2 format: the left hand's joint layout, actuator limits and the manufacturer's simulation model. Where this document names Wuji, it refers to that reference hand and its documentation.

Written 2026-12-01 (reflects three independent reviews) · Structure in `architecture.md`, behavior and regulation laws in `design.md`, sources in `references.md`.
Source tags: (G) GRIT, (S) self-sensing hand, (F) Fingers as Legs, (R) Ruka-v2, (W) Wuji. [design] is our decision, [hypothesis] is something to check on the real hardware.

---

## 1. How the Five Flows Fit Together

```
 CALIBRATION (real hand, arm, camera)
      |  stiffness, torque caps, delay, friction        |  force model, thresholds, limits
      v                                                 v
 LEARNING (simulation)                              RUNTIME (robot)
   assets -> teacher -> student -> export  ------->   perceive -> plan -> sequence
                                     policy file         -> command -> regulate -> actuate
 DATA (teleoperation)                                   ^            |
   demos -> imitation policy  --------------------------+            | logs
      ^                                                              v
      +----------------------  recordings  <-------------------------+
 EVALUATION: a gate between every two stages (sim -> bench -> arm -> objects)
```

- Calibration feeds both sides. It gives the simulation the actuation model and the randomization ranges, and gives the runtime the force model and thresholds.
- The runtime recordings go back to calibration (threshold readjustment) and to data (demonstrations).
- The next stage's hardware is attached only after an evaluation gate is passed.

## 2. Training Pipeline

### 2.1 The Original GRIT Flow (G-code)

| Stage | Content | Scale |
|---|---|---|
| Assets | Hand model (MJCF) + hand config + hand info (link and sensor table, reference posture per taxonomy entry) + 30 of the 83 objects | – |
| Teacher training | PPO, 2048 parallel worlds, privileged observations (full point cloud, contacts), asymmetric critic, Lagrangian constraints that raise and lower the penalty weights, initial assistance that offloads the object weight and then removes it | 150 M steps, about 4 hours on an RTX 5090 (Tesollo hand) |
| Student distillation | Hides contacts, the clock and object tracking, and gives only one partial point cloud at the start. DAgger 4000 iterations → PPO 600 iterations while reducing the KL to the teacher. A regrasp predictor is trained together | About 3 hours (Tesollo hand) |
| Evaluation | 1024 worlds, deterministic policy, one whole episode | – |
| Output | Policy weights + config snapshot (+ regrasp predictor) | No export code for the real hardware |

### 2.2 Actual State of the Bundled Wuji Teacher Policy

| Item | State | Effect |
|---|---|---|
| Hand | Right hand. For the left hand there is only a name and sign conversion table; the model file and the generation script are missing | The left-hand asset has to be built by ourselves |
| Model version | Based on the manufacturer's `hand2_beta1` (2.1 family) | Our target is 2.2 (fingertip tactile pad links added) |
| Support | Floor, no table | No experience with table height or edges |
| Success rate | Strict 73.0 % / lift 86.9 %. The lowest of the six published hands | Too low to use as is |
| Evaluation objects | Same as the 30 used for training | Performance on new objects is unknown |
| Randomization | Only hand start pose, finger start pose, taxonomy entry and target-point noise. No friction, mass, gain, delay or sensor noise | Sim-to-real robustness not secured |
| Actuation model | Stiffness 20 N·m/rad, torque cap 2.0 N·m on all joints | `design.md` C.7 |
| Taxonomy reference postures | The table of another hand (Tesollo) transferred by approximate inverse kinematics (error 0.122) | Needs to be re-marked |
| Student policy | Neither a config nor weights for Wuji | Distillation has to be run ourselves |

All sources are (G-code); the detailed locations are in the four notes in `notes/grit/`.

### 2.3 What to Change to Fit Our Hand

The order follows the dependencies.

1. **Build the left-hand 2.2 asset.** Add a GRIT-format overlay (free palm + constrained target body, 17 per-link contact-detection regions, fingertip auxiliary bodies, a forearm box) to the manufacturer's MJCF model of the left hand (`left.xml`, not included in this repository; set its path with the environment variable `WUJI_HAND_XML`). Check directly in the model the left-right conversion assumption (left joint angle = right joint angle, only the sign of the palm-face direction flipped) and the sign of the abduction joints. The hand-center coordinate transform is labeled "temporary" in the code, so it is derived again (G-code).
2. **Use measured values for the actuation model.** Per-joint torque caps come from the manufacturer's values; stiffness, damping and delay are replaced by the result of calibration C5. Turn off the blanket 2.0 N·m override.
3. **Re-mark the taxonomy reference postures on our hand.** Fit the joint angles and participating fingers of each of the 30 entries to the real hand geometry.
4. **Add a table.** Randomize the support height and the object position.
5. **Add randomization.** Start from the ranges (F) used on the Wuji hand: fingertip friction 0.30–1.30 (measured kinetic friction 0.88), gain scale 0.78–1.22, one-tick command delay, command low-pass. Add object mass and friction and observation noise to these. For the camera, refer to the model with 60 Hz sample-and-hold, 1–3 ticks delay, 3 % dropout and 2 mm position noise (F).
6. **Clean up the stage input.** Of the four stage slots in the student observation, two appear to retain a tick-based marker (inferred from reading the code, execution check needed). In the default configuration where the policy is used only for approach-and-grasp, train with the stage input set to 0 [design].
7. **Base the approach observation on the partial point cloud.** Change the fingertip–object nearest-point vector to be computed from the points seen by the camera instead of the whole object surface, so that the training and runtime conditions match [design].
8. **Make the lift start event-based.** Instead of the fixed 90 ticks, tie it to the grasp-established decision or randomize the start time, so that the policy does not rely on the clock [design].
9. **Put the force cap into training.** For each episode, draw the joint torque cap from the force-class range, apply it and include that value in the observation. Under the regulator's force cap, the commands the policy issues are clipped and the fingers slow down, yet the policy was trained with only one cap. Until this item is done, the policy drive is used only with the FIRM and POWER classes, and GENTLE is done with scripted closing or teleoperation [design].
10. **Export and consistency test.** Export the actor and the observation normalization statistics to ONNX. Feed the raw signals recorded in simulation into the runtime observation-building code and compare numerically whether the same vector as the simulation observation comes out. (F) ran a 32-bit ONNX model in the same way on a small computer mounted on the hand.

Only if the option of A.6 (use the policy also in lift and hold) is chosen, add "a periodic wrist acceleration and rotation disturbance during the hold segment".

### 2.4 What Must Travel with the Policy

The policy file alone does not work (G-code). Manage the following as one bundle.

- Config snapshot: stage-decision thresholds (proximity distance, hold tick count, rise ratio), occlusion start conditions
- Observation normalization statistics and the table of passed-through items, the order of the observation terms (1024 shape features last)
- Taxonomy table version number, hand-center coordinate transform, the 1024-reference-point file
- Joint order mapping: the GRIT order (per finger flexion, abduction, PIP, DIP) is the same as the dense order of the Wuji ROS 2 driver. Even so, use the method of commanding by name (recommended by W)
- Action-size constants (0.015 m, 0.03, 0.2 rad) and the control rate 25 Hz

## 3. Calibration Pipeline

Procedures that obtain values from the real hand, arm and camera. The results are stored in `configs/hand_<serial number>.yaml` with the date and the procedure version.

| # | Procedure | Method | Values obtained | Source |
|---|---|---|---|---|
| C1 | Zero and limits | Set the user origin, check the encoder calibration result. Match the soft limits to the joint ranges used in training | Origin, joint range | (W) |
| C2 | Free-motion model | Move each joint back and forth at several speeds, accelerations and palm postures (including the same 25 Hz step commands that the policy issues). Fit the joint torque with inertia, viscosity, friction and gravity terms | Per-joint `I, b, c, g`, noise width σ0 of the external-torque estimate | The free-motion training data method of (S) + [design] |
| C3 | Contact and force calibration | Press the finger segment onto a load cell with the arm. Steps (10 steps of equal depth, 2 s hold per step, return to the same stage, 3 times) and ramps (1 and 4 mm/s, 2 times each). Fit `F = F_th + a·Δs` with the mean over the latter half of the rising segment and validate with the ramps. Also compare the command-side torque (stiffness × offset) with the actual force | `F_th`, `a`, hysteresis width, error. Per segment (tip, middle, root), per posture | (S) |
| C4 | Load-speed threshold | Close the finger slowly (18–30 °/s) and fast (90–120 °/s) onto samples of different hardness. 15 times each per sample | `k*`, accuracy per decision window (for teleoperation) | (S) |
| C5 | Actuation identification | PIP·DIP frequency sweep → stiffness. Timed command response → delay. Ramp command → maximum speed. Loaded fingertip drag, 3 times → friction. Per-joint current → torque coefficient | Effective stiffness `K` (N·m/rad), damping, delay, friction, torque coefficient | (F) |
| C6 | Wrist response | Measure the realization ratio of wrist increments in simulation, then match the arm servo gains | `c_track` | [design] |
| C7 | Thermal and endurance | Record temperature for 5 hours of sequential driving of all joints. In addition, measure the time to reach 80 °C while holding the force of each class | Sustainable hold time per class | (R), (W) |
| C8 | Load capacity | Add weights until the posture collapses. Criterion: hold for 15–20 s. Per joint group and per wrist direction. Measure the force the thumb tip withstands separately | Class caps, the limit of the POWER class, the resultant force the thumb can support | (R) |
| C9 | Coordinates | Camera–arm calibration, hand-center coordinates, support-surface height | Transform matrices | – |

Acceptance criteria [design initial values]
- C3: if the ramp error at fingertip contact is 0.1 N or less, operate the classes in force units. If it is larger, divide the classes only by the joint torque cap and consider the tactile module first. For reference, in (S) the mean ramp error of five of the six spring channels was 18 mN (74 mN for thumb CMC2), and the servo current baseline was 42–255 mN.
- C3: catch the contact onset within 0.2 s, and fewer than 1 false detection in 100 closings in empty space.
- C4: accuracy of 90 % or more in the 350 ms window.
- C5: the difference between the 90 % rise times of the simulated step response and the real response is within 20 %.

In C3, evaluate the three channels (fingertip tactile, external-torque estimate, stall detection) together on the same data to fix the priority in `design.md` B.5.

## 4. Data Pipeline — From Teleoperation to Imitation Learning

```
 hand tracking (VR headset or glove) -> retargeting -> CommanderCmd -> L1 regulator -> hand
 wrist tracking ----------------------> arm IK ------------------------------------> arm
                                   record: images, joints, commands, finger states, forces
                                            -> demonstrations -> imitation policy
```

- **Mapping**: joint angles are obtained by matching the link direction vectors of the human hand to the robot links (not inverse kinematics that matches only fingertip positions) (the AnyTeleop method adopted by R).
- **Goes through the regulator**: L1 is used as is for teleoperation too. The person cannot feel the force, so the regulator handles the force after contact, and the closing speed sets the class. In (S) this approach raised the success rate for a fragile cup from 35 % to 80 % and for a 220 g water bottle from 45 % to 90 % (20 trials each).
- **Occlusion**: headset hand tracking is wrong when the ring and little fingers are hidden behind the index finger and the back of the hand. In (S), fingers that were actually extended were reported as bent. The ulnar hold policy (`design.md` B.12) reduces this problem.
- **Collection practice**: about 100 demonstrations per task. If Gaussian noise is added to the arm and hand joint states during collection, the operator makes corrective motions on their own, so recovery demonstrations accumulate (R).
- **Recorded items**: video, joint states, `q_h` (commander command) and `q_d` (command after regulation), finger states, force estimates. Recording `q_h` and `q_d` separately lets training use "what the person intended" and "what was actually executed" separately [design].
- **Policy**: video encoder (ResNet-18) + proprioception MLP → transformer → action-chunk output (the BAKU structure used by R). The success rates of the three tasks in (R) were 5.4–5.8 out of 10. Since an imitation-learning policy alone is not enough, this policy is also made one of the commanders and run under the regulator [design].
- **Feedback to the planning stage**: the grasp types chosen by the person in the demonstrations are collected as taxonomy-labeled data and used as prior knowledge for the planner [design].

## 5. Evaluation Pipeline

### 5.1 Simulation Metrics (G)

| Metric | Definition |
|---|---|
| Strict success | During the last 70 ticks (2.8 s) of the window the object is lifted 0.10 m or more and there is at least one contact (G-code. The paper's wording is "lifted 5 cm or more and held for 3 s") |
| Lift success | At the final moment the object is lifted by more than 5 cm |
| Contact precision | Contacts of the intended links / all contacts |
| Mean joint error | Root mean square of the deviation from the reference posture beyond the tolerance 0.3 rad |

- Protocol: 1024 worlds, deterministic policy, the whole window. Reproduction error about ±0.3 percentage points (G-code).
- What we add [design]: evaluation with objects not used in training (the paper uses 373 objects × 8 approach directions × 30 trials), the success rate of the whole grasp-and-carry, the contact-force distribution per class, the success rate within the randomization ranges.

### 5.2 Real-Hardware Metrics [design]

| Metric | Measurement |
|---|---|
| Grasp-and-carry success rate | 20 trials per object × condition. Results classified as success / crushed / dropped / slipped (the classification of S) |
| Regulator effect | Regulator on/off comparison, comparison of correct and wrong class |
| Contact detection | Delay until confirmation, false-detection rate in empty-space motion |
| Force hold | Error from the target, settling time |
| Class decision | Slow/fast misclassification rate in teleoperation |
| Thermal margin | Maximum temperature during the task, margin to 80 °C |
| Time | Duration of each stage |

Object set: the fragile cup and the 220 g water bottle (the two objects of S), a thin flat one and a cylinder and spool shapes (the real-hardware experiments of G), and a few from each of the three categories of (G) (fruit and vegetables, household tools, packaged food and drinks).

### 5.3 Gates

| Gate | Content | What may be attached after passing |
|---|---|---|
| G0 | Simulation regression: grasp-and-carry with the regulator | The real hand |
| G1 | Hand-only bench: contact detection and force hold against a fixed object, supervision behavior (command loss, simulated overtemperature) | The arm |
| G2 | Arm + hand, idle run through all stages without an object | Objects |
| G3 | Grasp-and-carry with sturdy objects | Fragile objects |
| G4 | Fragile objects, new objects | Extension of policy and planner |

## 6. Execution Pipeline — One Attempt

| Order | Job | Data | Note |
|---|---|---|---|
| 1 | Capture, segment the object, freeze the partial point cloud | RGB-D → `SceneState` | The simulated camera is trained at 0.30 m from the object, with point noise 3 mm, dropout 5 % and camera position noise 1 cm (G-code) |
| 2 | Decide taxonomy entry, approach direction, force class and place location | Image + instruction → `GraspPlan` | One VLM call per attempt |
| 3 | Move to the pre-shape | Arm trajectory | |
| 4 | Approach-and-grasp with the policy | Observation 1476 → action 29, 25 Hz | At most 3.6 s |
| 5 | Grasp confirmation, test lift | Finger events | Force ladder if needed |
| 6 | Lift 0.10 m | Wrist script | About 1 s + arm delay |
| 7 | Carry | Arm trajectory, acceleration compensation | Temperature monitoring |
| 8 | Put-down, release, retreat | Arm's support-contact detection, finger RETURN | Does not release if the support is not detected |
| 9 | Save the record | Signals of every cycle | Reused for calibration and data |

The record is kept at the regulation rate (500 Hz). Minimum items: `q`, `dq`, `effort`, `q_h`, `q_d`, finger state and `s`, `s̄`, `s_ref`, stage, temperature, wrist pose.

## 7. Milestones

No durations are given. Only the end condition of each stage is set.

| Stage | What is built | End condition |
|---|---|---|
| M0 | This design document | Review completed |
| M1 | L1–L3 of `handctl` + simulation HAL. Grasp and carry three basic shapes with scripted closing only, without learning | 90 % or more of 3 objects × 20 trials in simulation. Contact forces per class are distinguishable |
| M2 | GRIT reproduction (confirm the bundled teacher 73.0 / 86.9 %) → left-hand 2.2 asset → changes of section 2.3 → teacher retraining → student distillation | Student within 3 percentage points of the teacher. The lift success rate of the policy (P4) + regulator configuration is at least that of the teacher alone |
| M3 | HAL for our hand, calibration C1–C5 and C7, hand-only bench | Gate G1. Contact-confirmation delay 0.2 s or less, fewer than 1 false detection in 100 in empty space |
| M4 | Arm integration, C6 and C9, grasp-and-carry with scripts + regulator, without the policy | 16 or more of 20 trials each for the cup (GENTLE) and the water bottle (FIRM) (corresponds to the 80–90 % of S) |
| M5 | Student policy for P4, planner (VLM), recovery | Report the grasp-and-carry success rate on a new object set, analyze failure types |
| M6 | Teleoperation collection and the imitation-learning commander | 100 demonstrations and a policy evaluation on one task |

**M1 status (2026-12-02)**: implemented and run. 57 / 60 (95 %) succeeded over 3 objects × 20 trials (55 / 60 (92 %) under calibration-error and noise conditions), and the contact force per finger during carry was GENTLE 0.45 N / FIRM 0.73 N. The end condition was met. The 60 / 60 and 57 / 60 first written down were values with the hand-object friction fixed at 1.0, so they were measured again with friction actually applied. The detailed results and the corrected design are in `design.md` section F; the additionally tested objects and in-hand manipulation are in `extra-tasks.md`.

M1 can be started without the real hardware and without GPU training. Logic errors in the regulator and the sequencer are caught most cheaply here. The pseudo-code in `design.md` has gone only through document review (each review turned up new defects), so it is fixed in M1 while correcting it.

## 8. Risks and Countermeasures

| Risk | Basis | Countermeasure |
|---|---|---|
| Contact decision and force estimation from joint signals are inaccurate | In (S) the servo current was much worse than the spring | Check early in C2 and C3. Operate the classes with the tactile module, stall detection and torque caps only |
| Force limit of opposed grasps | Estimated from the thumb torque cap of the manufacturer's model: thumb tip 2–5 N, liftable weight 0.15–0.35 kg (estimate) | Measure with C8. Plan heavy objects as wrap grasps that use the palm as a support |
| The arm has no sensor to know the support contact | The hand has no such sensor | Check the arm specification. If there is none, first verify on the bench a method of detecting it from hand-side signals |
| Unknown whether the policy grasps properly under per-class force caps | The policy was trained with only one cap | Item 9 of section 2.3. Until then, GENTLE by scripts or teleoperation |
| Stiffness and torque mismatch between simulation and the real hand | `design.md` C.7 | Identify with C5, then retrain. Do not put the bundled policy directly on the real hardware |
| The approach observation requires the whole object shape | (G-code) | Start with shape completion, solve with item 7 of section 2.3 |
| Low success rate of the bundled Wuji policy | 73.0 % | Re-mark the taxonomy table, fix the actuation model, then retrain |
| Force loss due to heat | The 85 °C derating in (W), a note in (R) | C7, management of holding time, prefer wrap grasps |
| Changes in 2.2 Beta | The manufacturer announced changes to the form of the external interface; thermal design and load capacity not fixed | Keep the SDK dependency in the HAL only. Maintain a version compatibility table |
| Cannot see slip | A limitation of (S) | Force margin, acceleration limit, video check, tactile module |
| False alarms of the regrasp predictor | (G-code) | Not used for decisions, only recorded |
| Asset terms of use | The GRIT code is MIT, but part of the object set is for non-commercial research (README of G-code) | Replace the object set before commercial use |
