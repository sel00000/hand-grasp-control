# 04. References and Evidence

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the Wuji Hand 2.2 format: the left hand's joint layout, actuator limits and the manufacturer's simulation model. Where this document names Wuji, it refers to that reference hand and its documentation.

Written 2026-12-01 (three independent reviews incorporated) · This document records where the claims of `architecture.md`, `design.md` and `pipeline.md` come from.
It sorts them into three groups: **facts read from sources**, **what we decided**, and **what we could not verify**.

---

## 1. Source list

| Label | Source | Location | Note |
|---|---|---|---|
| (G) | Learning Dexterous Grasping from Sparse Taxonomy Guidance (GRIT), arXiv:2604.04138v2 | arXiv:2604.04138 | The code includes the Wuji Hand 2 model and a teacher policy |
| (S) | Self-Sensing Compliant Anthropomorphic Hand for Speed-Dictated Shared Force Control in Teleoperation, arXiv:2611.32937v1 | arXiv:2611.32937 | Contact sensing and force regulation |
| (F) | Fingers as Legs: Learning Self-Supported Locomotion and Manipulation with an Anthropomorphic Hand, arXiv:2609.17172v1 | arXiv:2609.17172 | Real-hardware reinforcement learning on the first-generation Wuji hand |
| (R) | Ruka-v2: Tendon Driven Open-Source Dexterous Hand with Wrist and Abduction for Robot Learning, arXiv:2603.26660v2 | arXiv:2603.26660 | Tendon-driven hand, teleoperation and imitation learning |
| (W) | Wuji Hand 2.2 (Beta) manufacturer documentation, copies | copies of the manufacturer's online documentation, collected 2026-11-19 (not included) | Collected 2026-11-19 |
| (W-model) | Manufacturer's simulation model | the manufacturer's MJCF model of the left hand (`left.xml`, not included in this repository; set its path with the environment variable `WUJI_HAND_XML`) | 2.2 left hand |

The GRIT code (about 46,000 lines) was read in four parts. Notes with line numbers are in `notes/grit/`.

| Note | What it covers |
|---|---|
| `notes/grit/A_episode_stage_machine.md` | Episode stages, lift script, termination conditions, drop detection and retry, success definition, initial conditions, the student's stage detection |
| `notes/grit/B_action_lowlevel_wuji.md` | Action layout and scale, wrist constraint, finger actuators, Wuji model structure, taxonomy table, physics settings |
| `notes/grit/C_observation_policy_distill.md` | Observation layout, shape features, the student's occlusion and history, network, distillation, signals a real robot must supply |
| `notes/grit/D_reward_contact_training.md` | Reward composition, contact and force quantities, constraints, curriculum, PPO, randomization, evaluation |

The notes are the result of reading the code, not of running it. Items marked "(inference)" in the notes are guesses.

## 2. Notes per source

### 2.1 GRIT (G)

**What it is.** A two-stage structure that uses 30 human grasp types as "sparse guidance": a planner picks the grasp type and wrist orientation, and a conditioned policy moves the fingers. A teacher that uses privileged information is trained first, then distilled into a student that uses only observations available on a real robot.

**Main numbers in the paper**
- On new objects (the RoboCasa subset of Objaverse, 373 objects, 240 trials per object), the overall success rate is 87.9 %. Baselines: RDG 81.9 %, GraspXL 86.0 %. Upper bound with the best grasp type chosen: 92.3 %.
- The success rate per grasp type varies strongly with shape (table below). For fruit and vegetables the gap between best and worst is 25.07 percentage points.
- Combining the rewards by multiplication gives better grasp-type compliance than addition (contact precision up 28.57 %, joint error down 57.83 %).
- Limitations (stated by the authors): it depends only on the first image and has no real-time feedback. Fine targets such as a functional part (for example a drill handle) are hard to specify.

**Success rate by grasp type × object category (%)** — Table II of the paper. Only 16 of the 30 types are listed. The text does not say which hand the results are for.

| Grasp type | Fruit and vegetables | Everyday tools | Packaged food |
|---|---|---|---|
| Large Diameter | 88.38 | 76.71 | 94.19 |
| Medium Diameter | 88.55 | 76.80 | 94.31 |
| Small Diameter | 86.67 | 78.65 | 93.76 |
| Adducted Thumb | 86.14 | 75.18 | 93.13 |
| Prismatic 4 Finger | 84.50 | 75.68 | 92.06 |
| Prismatic 3 Finger | 82.75 | 72.60 | 90.56 |
| Prismatic 2 Finger | 82.09 | 72.00 | 89.82 |
| Palmar Pinch | 84.81 | 74.28 | 91.96 |
| Tip Pinch | 63.71 | 66.53 | 79.46 |
| Power Sphere | 88.78 | 76.16 | 93.74 |
| Tripod | 81.53 | 71.07 | 89.01 |
| Lateral | 70.40 | 67.78 | 83.54 |
| Extension Type | 83.97 | 73.22 | 90.71 |
| Sphere 4 Finger | 85.97 | 73.38 | 92.74 |
| Sphere 3 Finger | 77.55 | 70.66 | 87.33 |
| Ventral | 87.22 | 75.25 | 93.42 |

Used as prior knowledge for the planner: if unsure, start with the wrap-type family; for thin, flat objects use the fingertip family (in the paper's real-robot experiment, the diameter family ended with an empty hand on a knife-shaped object and a four-fingertip type succeeded); for cylinders and spool shapes use medium diameter.

**What we confirmed in the code (Wuji teacher configuration)**

| Item | Value | Note |
|---|---|---|
| Control rate | 25 Hz (physics 5 ms × 8) | A, B |
| Intervals | approach ticks 0–89, lift ticks 90–139, hold ticks 140–269 | A |
| Action | 29 = wrist translation 3 + 6-D rotation residual 6 + fingers 20 | B, C |
| Action scale | 0.015 m, rotation interpolation 0.03, fingers 0.2 rad (per tick) | B |
| Finger target | `clamp(measured angle + 0.2·a, range)`. Not accumulated; re-anchored to the measured angle every tick | B |
| Lift | world +z 4 mm/tick (0.1 m/s), rotation fixed, finger increment ×0.5, target lead limit 0.04 m, stops when the object has risen 0.10 m | A, B |
| Drop | after tick 105, no contact + below 5 cm for 5 consecutive ticks | A |
| Retry | stage clock rewound to tick 50, 40 ticks of re-approach, at most once | A |
| Observation width | teacher 1269, student 1476 (including 1024 shape features) | C |
| Student stage detection | hand center–surface below 0.06 m for 5 ticks → next stage, wrist z up 0.10 m → hold (defaults, targets of automatic calibration) | A, C |
| Network | shape encoder 1024→256→128→64, trunk 256-256-128-64, output 29, tanh | C |
| Actuator | position servo kp 20, damping ratio 1, torque limit overwritten by the configuration to 2.0 N·m for all joints | B, D |
| Randomization | only hand and finger start pose, grasp type, goal-point noise | D |
| Success rate (bundled teacher) | strict 73.0 % / lift 86.9 % | README |
| Code for a real robot | none (no ONNX, ROS or real-robot wrapper) | C |

**Where the paper and documentation differ from the code**

| Paper / documentation says | Code | Note |
|---|---|---|
| Action = wrist 7 + joints | Wrist 9 (translation 3 + rotation 6) + joints 20. The "rotation 3 + reserved 3" in ENV.md is also wrong | B, C |
| The target accumulates | Re-anchored every tick to the measured pose and measured angle. Accumulation only in the lift script | A, B |
| The wrist uses a Baumgarte correction force | A MuJoCo constraint (weld), a soft coupling with a time constant of 0.04 s | B |
| Reward `r_h·α_h + r_o·α_o − r_pen` | A product of coefficients mixed with additive terms. Contact ratio and grasp-type compliance are inside the product | D |
| Success = lifted 5 cm and held for 3 s | Lift = above 5 cm at the last moment. Strict = at least 0.10 m + contact for 70 ticks (2.8 s) | A, D |
| Strict success = fingers in the grasp-type band | The criterion has no grasp-type band check (lifted + one contact) | A, D |
| The student has a history of the last 10 steps (LSTM) | An MLP that stacks a 3-tick history, no recurrence | C |
| The target wrist orientation is given by the planner | In training it is the start wrist orientation plus noise | A, C |
| Training objects: 30 YCB | 30 objects from the GraspXL / RobustDexGrasp set. Evaluation uses the same 30 | D |
| The lift assistance fades out gradually | In the mode that is used it is scripted to the end | A, D |
| The student does not see the clock | Two of the four stage slots seem to retain a tick-based flag (inference) | A, C |
| Wuji asset: joint ranges not changed | Ranges are narrowed (for example MCP flexion −0.2…1.57 rad) | B |

**What we took**: the planning–control split and the taxonomy framework, the approach-and-grasp policy, the action and observation contract, the lift rule, drop detection and retry, the teacher→student training flow, the evaluation metrics.
**What is missing**: a grasp force target, transitions based on grasp-established detection, carry, put-down, release, real-robot inference code, sim-to-real randomization.

### 2.2 Self-sensing hand (S)

**What it is.** A shared-control scheme in which the elongation of a spring placed in series with each tendon is read by a potentiometer in the forearm, so that joint angles and contact forces are estimated without sensors in the fingers; when contact is detected, the hand takes over force regulation. The speed at which the human closes the hand sets the force level.

**Hardware.** ADAPT Hand V2.1 structure, 21 degrees of freedom from 15 servos, 6 sensing channels (MCP of the four fingers + 2 for the thumb CMC). Hand tracking with Apple Vision Pro, UR5 arm, ROS 2.

**Main numbers**
- Joint angle estimation error about 3° (max 3.7°), R² ≥ 0.98.
- The force model `F = F_th + a·Δs` covers the loading direction only. Dead band 0.36 N on average, loading–unloading hysteresis 0.36 N on average. Ramp validation error 18 mN on average (five channels), up to about 0.8 N.
- Doing the same estimation from servo current gives a static explained variance of 23 % on average (spring: 94 %) and a ramp error of 42–255 mN.
- The dead band grows from about 0.4 N to 1.2 N as the contact location moves toward the palm. To estimate force numerically, one must know which segment is touching.
- Force loop closed on the estimate alone: settles in 2.6 s on average when loading and 5.3 s when unloading. The actual force is 40–100 mN lower than the target.
- Closing-speed decision: slow 18–30 °/s, fast 90–120 °/s. With one threshold, 95 % over 240 trials with eight samples. 11 of the 12 errors were fast → slow. Above 90 % from 220 ms, window limit 350 ms.
- Contact-confirmed example: 0.17 s.
- Teleoperation success rate (20 trials each): fragile cup 35 % → 80 % (closed slowly), 220 g water bottle 45 % → 90 % (closed fast). Without regulation, the cup was crushed in 13 of 20 trials and the bottle slipped in 11 of 20.
- In a continuous task the estimated force is about 0.5 N for a gentle grasp and about 1 N per finger for a firm grasp, more for the thumb.
- Headset tracking is wrong when the ring and little fingers are occluded. A demonstration of writing with a pen while holding a sponge, using per-finger authority allocation.

**Limitations stated by the authors**: only two force classes, and the threshold is set empirically. The spring stiffness causes saturation under heavy loads. The contact location cannot be known, and tangential force and slip are not seen.

**What we took**: per-finger state machine and transition conditions, adaptive baseline, contact onset and confirmation detection, class selection by load speed, force target rule, a force loop with a dead band driven by velocity commands, delayed release, authority allocation policy, calibration procedure.
**Values the paper does not give**: `α`, online `κ_σ`, `s_c`, `T_min`, `m_fast`, `T_open`, `Kp`, `e_db`. The values in `design.md` B.13 are initial values we chose.
**What changed in the transfer**: the hand in this paper has position-controlled servos and cannot be commanded a force directly, so it fed back a measured signal. On a hand driven with impedance, the command-side torque (stiffness × offset) is known, so we regulate that, and use the paper's signal logic for contact detection (`design.md` B.5, B.6). The closing speed is also read directly from the speed of the commander's target instead of from the slope of the spring signal (`design.md` B.4).

### 2.3 Fingers as Legs (F)

**What it is.** A study that takes the commercial Wuji right hand (738 g, 20 joints) without modification and trains policies that crawl using the fingers as legs, get up after a fall, and press keys and push objects while supporting its own body, then deploys them on the real hand.

**Facts that matter to us**
- The product documentation the paper cites is v1. Its joints are not back-drivable, and the paper used the manufacturer's position-control interface and factory gains unchanged. The drive characteristics differ from our target, Hand 2 (back-drivable, MIT mode). So we take the **method** and not the **numbers**.
- Execution structure: serial driver 500 Hz, policy 50 Hz, 32-bit ONNX, a safety monitor that watches communication, electrical limits and posture. Motor current is used only by the safety monitor. 1.0 A limit per joint.
- Action: an increment of the joint target `α_q·tanh(a)`, 0.028–0.060 rad depending on the task. The firmware's position-command low-pass is set to 3 Hz, and the simulation also has a one-step delay and a 3 Hz filter.
- Simulator calibrated from measurements: joint stiffness is 15–22 times the nominal model (18.7 ± 2.5), fingertip kinetic friction 0.88 (0.80–0.97), closed-loop delay about 19 ms, joint speed after the filter 2.8 / 2.5 rad/s.
- Randomization: fingertip friction 0.30–1.30, gain scale 0.78–1.22, payload center of mass and force scale. Privileged information only for the critic.
- Pushing: hand and object are tracked by an overhead camera. Final error averages 17 mm over 15 deliveries. Arrival is judged as within 2 cm followed by 1 s within 5 cm.

**What we took**: the procedure of fitting the simulator by real-world identification, separate policy and driver rates, incremental actions with matched filter and delay, ONNX export, the safety monitor, a starting point for randomization ranges, the order and arrival criterion of non-prehensile transport.

### 2.4 Ruka-v2 (R)

**What it is.** An open tendon-driven hand. It adds a 2-DOF wrist and finger abduction, and shows the process used for teleoperation and imitation learning.

**Main numbers**
- Joint↔motor mapping: `p = p_min + c · θ/(θ_max − θ_min) · (p_max − p_min)`. Automatic per-motor calibration (from the point where the tendon starts to tighten to the mechanical end).
- Joint-angle error of this mapping 8.26° on average (10.68 % of the range), measured with an external magnetic encoder (AS5600).
- Steady-state temperature over 5 hours of continuous operation: finger motors about 30 °C, thumb about 47 °C, wrist about 44 °C.
- Static load: finger DIP–PIP 1200 g (15 s), MCP 780 g, abduction 150 g, thumb 835 g (20 s), wrist 835–1215 g.
- 13 teleoperation tasks. Completion time down 51.3 % and success rate up 21.2 % compared with version 1 (10 users).
- Imitation learning: about 100 demonstrations per task, Gaussian noise injected into the joint state, BAKU architecture. Success rates of 5.4–5.8 out of 10 on three tasks.
- In the comparison table the Wuji hand is listed as 20 DOF direct drive, with an internal-test note saying output was thermally limited after about 40 minutes of continuous operation. It does not say which generation of hand.

**What we took**: the mapping and calibration for a tendon-type HAL, the human-hand → robot-hand mapping method, tips for collecting demonstrations, the imitation-learning policy structure, procedures for thermal, load and accuracy tests, and the lesson that "wrist DOF and abduction decide task success" (our hand has no wrist joints, so the arm plays this role).

## 3. Wuji Hand 2.2 facts (W)

These were read from the copies of the manufacturer's documentation collected on 2026-11-19. The 2.2 is a Beta, and the documentation itself says it "does not represent the final product".

| Item | Content |
|---|---|
| Structure | 20 active DOF (4 per finger), back-drivable direct-drive revolute joints, no nonlinear mechanical coupling. Weight 800 g (including soft pads and cables, excluding the stand) |
| Control | Field-oriented control (FOC), 1000 Hz × 20 axes. MIT mode (default) and position control mode (Beta) |
| MIT mode | τ = Kp·(q_d − q) + Kd·(dq_d − dq) + τ_ff. effort unit A. The kp and kd of `set_mit_params` are SDK-specific values and have no defined physical unit |
| Position mode | Output limit in N·m, default 300 % of the joint's rated torque. The effort feedback is an estimate of the net torque on the joint side |
| Communication | RJ45 100BASE-TX, 12 V. SDK (Python, C), ROS 2 driver. Commands up to 1 kHz |
| Streams | `joint_states` (position, velocity, effort), `joint_diagnostics` (current, bus voltage, MCU temperature, error code, communication quality), `imu` (about 100 Hz), `fingertip_tactile` per finger if a tactile module is fitted |
| Joint order | Thumb 0–3 (cmc_flex, cmc_abd, mcp, ip), four fingers with 4 each (mcp_flex, mcp_abd, pip, dip) |
| Joint ranges | Thumb −68…74° / −85…40° / −60…90° / −60…90°, fingers −60…90° / −40…40° / −60…120° / −60…90° |
| Thermal protection | No derating below 85 °C MCU, current limit decreases linearly at 85–95 °C, 0.1 A at 95–100 °C, over-temperature stop above 100 °C. The warning turns on above 85 °C and off below 80 °C |
| Protective actions | Fault on overcurrent lasting 500 µs, on loss of communication the motors stop and need explicit re-enabling, emergency stop |
| Driver | No command watchdog. If commands stop, it neither resends nor stops |
| Three layers | Frame, soft pads, a cover without sensing function |

Actuators of the manufacturer's 2.2 left-hand model (W-model): position servo kp 0.18–0.69, kv 0.008–0.031, torque limit ±2 N·m for finger MCP flexion, ±0.6 for the thumb CMC, ±0.3 for the thumb MCP and IP and for PIP and DIP, ±0.2 for abduction. An accelerometer and gyro sensor at the wrist position and sensing pad frames at the fingertips are modeled.

## 4. What we decided

These are not in the sources and were newly decided in this design. They are marked [design] in `architecture.md`, `design.md` and `pipeline.md`.

- A regulator that is used independently of the kind of commander (common to policy, script, teleoperation and imitation learning)
- A force cap (offset limit) that is on in every state, and a per-joint closing sign
- Three channels of contact evidence (tactile, external-torque estimate, stall detection) and the judgment that "joint effort is not used as is"
- The two modes of REGULATE (LIMIT, HOLD_FORCE), the roles (FORCE, ANCHOR, PASSIVE), the contact kinds (object / self / unknown), the state summary and notifications
- Taking over force hold seamlessly from the previous target, and using the command-side torque as the feedback quantity
- Using the thumb as the support and pre-applying an offset matched to the sum of the finger forces, setting the support's cap to 70 % of the joint cap, and the rough estimate of the thumb limit
- In teleoperation, the rule that reads the closing speed from the commander's target to pick the class, and the 1 rad/s boundary
- Obtaining the closing direction from the grasp-type reference posture
- Stage P5 (grasp check and test lift), the force ladder, and all of P7–P10
- The principle "do not open if the object may be in the hand" and its test (after lifting, or some finger is in REGULATE), and the RECOVER and SAFE procedures
- The grasp-established test (proximity + contact confirmed on the required finger set)
- The default configuration that uses the policy only for approach-and-grasp, and the usage restriction before class caps are put into training
- Acceleration feed-forward during carry, and per-class acceleration limits
- The rule not to release unless support contact is detected, and the requirement for an arm load estimate
- The rule not to change stiffness while holding
- The force class POWER and the class values, the 80 °C self-warning temperature, the command-loss time, and the initial values marked [design] in `design.md` B.13
- The list of training fixes (`pipeline.md` 2.3) and the gates and order of progress

These decisions were revised through three independent reviews (`design.md` section E). In all three, new problems appeared in the revised version. It has never been run in simulation or on a real robot. M1 (simulation skeleton) of `pipeline.md` is the first verification.

## 5. What we could not verify

| Item | Status | How to verify |
|---|---|---|
| GRIT's force unit conversion (state value 1.0 = 100 N) | Inference. The "loose cap" judgment rests on it | Check the sensor definition, or run it |
| Whether the joint-side torque limit was applied in training | The actuator limit is overwritten with 2.0, but it is not confirmed whether the physics engine applies the joint-side limit (0.2–2.0) | Run it and record joint torque |
| Range of the object start position | Note A says ±0.2 m (the initialization path actually used), note D says ±0.001 m (the configuration value); they disagree | Run it |
| Leak of the tick flag into the student observation | Two notes each reach the same conclusion from the code. Not confirmed by running | Print the observation vector |
| Wrist increment realization rate of about 25 % | Read from a code comment | Measure in simulation |
| Validity of the left-hand conversion | Cannot verify because the left-hand model is not in the repository | Check after building the left-hand asset |
| Wuji state stream rates | The documentation says "depends on the device" | Measure |
| Physical values of MIT mode kp and kd | Not defined | Calibration C5 |
| Thermal and load capability of the Wuji 2.2 | The manufacturer states it is not finalized | Calibration C7, C8 |
| Contact detection ability of the external-torque estimate, and agreement between command-side torque and actual fingertip force | Hypothesis | Calibration C2, C3, C5 |
| Whether the arm has a force estimate that can tell support contact | The arm is not chosen | Check the arm specification |
| The whole control logic of this design | Passed three document reviews only. The last revised version was not reviewed (`design.md` section E). Never run | `pipeline.md` M1 |
| The force 2–5 N that the thumb tip can bear | A value estimated from the manufacturer model's torque limit and rough segment lengths | Calibration C8 |
| Why the bundled Wuji policy scores lower than for other hands | Not explained in the code. Only circumstantial evidence: the taxonomy table predates the approximation and the actuator configuration is a blanket value | Compare by retraining after the fixes |
