# 01. Architecture — The Control Stack for Grasping and Carrying an Object

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the Wuji Hand 2.2 format: the left hand's joint layout, actuator limits and the manufacturer's simulation model. Where this document names Wuji, it refers to that reference hand and its documentation.

Written 2026-12-01 (reflects three independent reviews) · Target hardware: our 20-DoF hand (Wuji Hand 2.2 format, left hand as the reference) + a robot arm + one RGB-D camera
This document covers "what lives where and what the parts exchange". The stage-by-stage behavior, the regulation laws and the algorithms are in `design.md`, the training, calibration and evaluation flows are in `pipeline.md`, and the sources of the evidence and numbers are in `references.md`.

Source tags: (G) GRIT paper and code, (S) the self-sensing hand paper, (F) Fingers as Legs, (R) Ruka-v2, (W) Wuji manufacturer documentation and model.
Sentences without a tag, and those marked [design], are decisions of this project; [hypothesis] marks something that must be checked on the real hardware.

---

## 1. The Problem

"Given an instruction (e.g., move the cup to the shelf) and a scene image, the hand grasps the object, lifts it, carries it and puts it down."
We split this job into three questions.

| Question | Layer that answers | Main reference |
|---|---|---|
| In what shape, from which direction and how hard should the hand grasp? | Planner (L4) | GRIT's taxonomy-based grasp planning |
| In what order does it move, and when does it go on to the next stage? | Sequencer (L3) + motion generation (L2) | GRIT's episode stages, the finger state machine of the self-sensing paper |
| After contact, how are the force set and held? | Regulation (L1) + driver (L0) | Contact detection and force regulation in the self-sensing paper, Wuji control modes |

The four references cover only different pieces of this problem. On one sheet:

| Needed function | GRIT (G) | Self-sensing hand (S) | Fingers as Legs (F) | Ruka-v2 (R) |
|---|---|---|---|---|
| Choose grasp shape and approach direction | VLM + 30 taxonomy entries | (a person decides) | – | (a person decides) |
| Wrap the fingers around an arbitrary object | Taxonomy-conditioned reinforcement-learning policy | Follows the human hand motion as it is | – | Teleoperation / imitation learning |
| Contact detection | Not in the student policy (inferred from joint stall) | Detected from the series-spring signal | – | – |
| Grasp-force target and regulation | **None** (only a loose cap) | Per-finger force regulation, force class chosen by speed | – | – |
| Lift | Time-based script (+z 0.1 m/s) | A person operates the arm | – | Person / imitation learning |
| Carry | **None** (stops after holding) | Demonstrates following and tilting while holding | Pushing to move (non-prehensile) | Imitation-learned pick-and-place |
| Put-down and release | **None** | RETURN state (hands authority back) | – | Imitation learning |
| Failure recovery | If the object was lost but is near, one re-approach | Noise rejection, delayed release | Fall-recovery policy | Learns recovery from noise-injected demonstrations |
| Wuji hand sim-to-real | Includes the Wuji Hand 2 model and teacher policy, no randomization | – | Simulator calibrated on measurements, position-increment actions, safety monitoring | – |
| Driver abstraction and calibration | Hand registry structure | Spring calibration procedure | System identification procedure | Linear joint-to-motor mapping, auto calibration, thermal and load tests |

The blank cells shown in bold (grasp-force target, carry, put-down) are the parts this design has to fill in.

## 2. Five Ideas Behind the Design

1. **Separate the commander and the regulator.** One side says "go there" to the fingers (the commander: a learned policy, a script, a teleoperator, an imitation-learning policy). The other side says "contact is made, hold this force" (the regulator). (S) covered only the case where the commander is a person. For the regulator, whoever the commander is, it is the same joint command `q_h`. [design]
2. **Stage transitions are triggered by events, not by a clock.** In the GRIT teacher policy, the lift starts at tick 90 (3.6 s) whether or not contact exists (G-code). On the real hand, the lift happens only after the event "grasp established" is confirmed. [design]
3. **Force is handled as a "target offset from the measured angle".** GRIT's finger command is `target = measured angle + 0.2·a` (G-code). For a finger stopped by the object, this offset is the torque (stiffness × offset). So the cap on the offset is the cap on the static force, and regulating the offset directly is force control. The regulator uses only this one knob, and this cap is always on, independent of the contact decision. The impact at the moment of contact is handled by the closing-speed limit and the firmware cap. [design]
4. **Only the grasp itself is left to the learned policy.** The policy was trained only for the approach and the grasp. Carrying and putting down were never trained, and the student policy cannot see the object after it has grasped it (G-code). After the grasp is established, the regulator and scripts take over. [design]
5. **Hide the hardware behind one thin layer.** Our hand (Wuji Hand 2.2 format) accepts joint impedance (MIT mode) directly (W), but the same interface should also allow a hand that accepts only position commands or a tendon-driven hand (R) behind it. [design]

## 3. Layer Structure

```
            user instruction (text)                   RGB-D camera
                     |                                      |
   +-----------------v--------------------------------------v------------+
L4 | PLANNER (event)     GraspPlan: taxonomy, wrist target, force class,  |
   |                     place pose, constraints, fallback list           |
   +-----------------+----------------------------------------------------+
                     | GraspPlan
   +-----------------v----------------------------------------------------+
L3 | SEQUENCER (25 Hz)   phases P0..P10, timeouts, retry / re-plan,       |
   |                     who drives the wrist, who drives each finger     |
   +------+------------------------+---------------------------+----------+
          | phase, authority       |                           |
   +------v----------+   +---------v--------+   +--------------v----------+
L2 | POLICY (25 Hz)  |   | SCRIPTS          |   | TELEOP / IL (optional)  |
   | GRIT student    |   | reach, lift,     |   | retargeting, BAKU-style |
   | approach+close  |   | carry, place     |   | policy                  |
   +------+----------+   +---------+--------+   +--------------+----------+
          |     CommanderCmd: finger targets q_h[20], wrist target        |
   +------v------------------------v---------------------------v----------+
L1 | REGULATOR (500 Hz)  per finger: MONITOR / DETECT / REGULATE / RETURN |
   |   contact detect, force loop, grip adaptation  |  SUPERVISOR (safety)|
   +------+------------------------------------------------+--------------+
          | HandCommand: q_d, dq_d, tau_ff, effort limits   | wrist target
   +------v---------------------------+   +-----------------v-------------+
L0 | HAND HAL -> our hand             |   | ARM: IK + joint servo         |
   | MIT / position mode, 1 kHz FOC   |   | (the hand has no wrist joint) |
   +----------------------------------+   +-------------------------------+
          ^ feedback to L1..L3: q, dq, effort (current), temperature,
            fingertip tactile (if fitted), hand IMU, arm pose
```

| Layer | Name | Rate | What it does | Input → output |
|---|---|---|---|---|
| L4 | Planner | Event (once per attempt) | Designates the target object; decides the taxonomy entry, approach direction, force class and place location | Instruction text, RGB-D → `GraspPlan` |
| L3 | Sequencer | 25 Hz | Advances the grasp-and-carry stages, enforces time limits, handles retry and re-plan, assigns authority | `GraspPlan`, events → stage, authority table |
| L2 | Motion generation (commander) | 25 Hz | Generates finger targets and wrist targets | Observation → `CommanderCmd` |
| L1 | Regulation and supervision | 500 Hz (target) | Contact detection, force regulation, grasp hold, safety limits | `CommanderCmd`, hand feedback → `HandCommand` |
| L0 | Driver (HAL) | 1 kHz (firmware) | Joint impedance and current control, applies limits | `HandCommand` → motors |
| – | Arm | Arm controller rate | Follows the wrist target pose (inverse kinematics) | Wrist target → arm joints |
| – | Perception | 10–30 Hz during approach | Object point cloud, object pose, support-surface height | RGB-D → point cloud, pose |

Basis of the rates: the policy rate of 25 Hz is GRIT's control rate (physics 5 ms × 8) (G-code). Separating the 500 Hz regulation from the policy follows the structure (F) used on the Wuji hand (driver 500 Hz, policy 50 Hz). 1 kHz is the axis control frequency of Wuji Hand 2, and the SDK accepts commands up to 1 kHz (W). The documentation does not give the actual rate of the hand state stream, so the L1 rate is fixed after measuring it [hypothesis].

### 3.1 L4 Planner

- GRIT method: draw the 3D axes of candidate wrist poses on the scene image, give it to the VLM together with the instruction, and have it pick one of the 30 taxonomy entries (G). One taxonomy entry is a frame made of 20 reference joint angles, marks for the participating fingers and links, and the contact-surface direction per link (for the reward computation). Of these, what goes into the policy is the 20 differences from the reference joint angles and the 17-entry link mask (G-code).
- What this design adds to the plan output [design]: force class (GENTLE / FIRM / POWER), expected mass and friction, place location and constraints (e.g., keep upright), authority policy (whole hand / per finger / ulnar hold), and the next candidate taxonomy entry on failure.
- Prior knowledge for choosing the taxonomy entry: the favorable entry depends on object shape. For thin, flat objects, fingertip-oriented entries worked; for cylinders, the medium-diameter wrap succeeded; overall, power-oriented entries had higher success rates than precision entries (G, table in `references.md`).

### 3.2 L3 Sequencer

- A state machine with eleven stages (P0 standby … P10 retreat) and the recovery and safety states. Each stage defines "who moves the wrist, who moves the fingers". Details in `design.md` section A.
- What GRIT gives: three segments (approach → lift → hold), the drop decision and the re-approach rule (G-code). What is missing: grasp confirmation, carry, put-down, release, retreat.

### 3.3 L2 Motion Generation (Commander)

| Commander | Stages where it is used | Output | Source |
|---|---|---|---|
| GRIT student policy | P4 approach-and-grasp | 9 wrist increments + 20 finger increments (tanh, [−1, 1]) | (G-code) |
| Script | P3 pre-shape, P5 load test, P6 lift, P7 carry, P8 put-down, P9 release (open posture), P10 retreat, RECOVER, SAFE | Wrist trajectory; finger pre-shape, hold posture and open posture | The lift rule of (G-code) + [design] |
| Teleoperation | Data collection, exception handling | Maps the human hand posture to robot joint angles | (S), (R) |
| Imitation-learning policy | Tasks other than grasping (later) | Action chunk | (R) |

All commanders emit the same `CommanderCmd`. So the regulator (L1) stays the same when the commander changes.

### 3.4 L1 Regulation and Supervision

- Force cap: in any state, the amount by which the target sent leads the measured angle in the closing direction is clipped to a per-class limit. Even if the contact decision is late or wrong, the static torque does not exceed the limit [design].
- Independent state machine per finger: MONITOR (follow the commander as is) → DETECT (suspected contact onset) → REGULATE (either the LIMIT mode, where the commander keeps moving, or the HOLD_FORCE mode, where the regulator holds the force) → RETURN (release the force and hand authority back) (the state machine of S + [design]).
- Contact evidence [design]: the contact onset is taken from whichever is available among fingertip tactile, external torque estimate (joint effort minus the free-motion model) and stall detection (torque applied but no movement). Whether there is contact while holding is judged by stall detection or fingertip tactile. Under impedance control the joint current only follows the commanded torque, so effort is not used directly as a contact signal. Contact with the hand's own palm or another finger is distinguished from object contact.
- Roles [design]: fingers that follow the force target (FORCE), fingers that support their sum (ANCHOR, mainly the thumb), fingers that do not take part in the grasp (PASSIVE). After entering force hold, the cap for the anchor finger is 70 % of the joint torque limit, not the force class.
- Supervisor: joint, speed and force limits, command loss from the commander that holds authority, temperature, communication, stall. It combines the safety monitoring of (F) and the protective behavior of (W).

### 3.5 L0 Driver (HAL)

Three implementations sit behind one interface [design].

| Implementation | Target | How force regulation is realized |
|---|---|---|
| Impedance type | Our hand (Wuji Hand 2.x format, MIT mode) | Matches the torque known on the command side (stiffness × offset) to the target. The firmware effort limit is the last cap |
| Position type | Hands that accept only position commands (e.g., first-generation Wuji, servo hands) | Moves the target position a little at a time so that the measured signal matches the target (Eq. 5 of S) |
| Tendon type | Ruka family | Position type + linear joint-to-motor mapping and calibration (R) |
| Simulation | MuJoCo | Position actuator kp, forcerange |

## 4. Hardware Mapping — Our Hand in the Wuji Hand 2.2 Format

| What is needed | Interface provided (W) | Use in the design |
|---|---|---|
| Joint impedance | MIT mode (default): τ = Kp·(q_d − q) + Kd·(dq_d − dq) + τ_ff | The default drive mode of L1. Kp and Kd are in SDK-specific units, so the physical stiffness is obtained by calibration |
| Force cap | `effort_limit`: in MIT mode in A (example output 1.5 A), in position mode in N·m (default 300 % of rated torque) | Cap per stage and force class |
| Force-related signals | `joint_states.effort`: measured current (A) in MIT mode, joint-side net torque estimate (N·m) in position mode. Stated explicitly not to be an external-force sensor value | Material for estimating the external torque by subtracting the free-motion model [hypothesis: accuracy must be verified] |
| Tactile | `fingertip_tactile/<finger>`: `point_forces`, `total_force` [N]. Only on hands fitted with tactile modules | First-priority force signal when present |
| Inertia | Hand IMU about 100 Hz (accelerometer sampled at 400 Hz, 100 Hz low-pass), no attitude estimate | Carry-acceleration compensation, impact detection |
| Temperature | `joint_diagnostics.mcu_temp_c_fb`. Above 85 °C the current cap decreases linearly, 0.1 A at 95–100 °C, stop above 100 °C | Thermal monitoring, management of holding time |
| Communication | RJ45 100BASE-TX, per-finger RS485 inside the hand. Commands up to 1 kHz | Communication quality monitoring |
| Protection | Fault on 500 µs sustained overcurrent, motor stop on communication loss with re-enable required, emergency stop | Overlaps with the supervision layer |
| Joints | 20 independently driven, backdrivable, order thumb 0–3 · index 4–7 · middle 8–11 · ring 12–15 · little 16–19 | No wrist joint, so the arm makes the wrist pose |
| (Requirement on the arm side) | The hand has no sensor that tells whether it touched the support | To know the support contact at put-down, the arm's force estimate (wrist force sensor or joint torque) is needed [design] |

Points to note
- The ROS 2 driver has no command watchdog. If commands stop, it neither resends the last command nor stops (W). The monitoring has to be done by our L1.
- The manufacturer documentation is for the 2.2 (Beta) prototype without tactile sensing, and states that the thermal design and load capacity are not yet fixed (W). Temperature and force numbers are measured again on the real hardware.
- The joint torque limits of the manufacturer's simulation model are 2.0 N·m for finger MCP flexion, 0.6 for thumb CMC, 0.3 for thumb MCP·IP and for PIP·DIP, and 0.2 for abduction (W-model). Estimated roughly from the segment lengths, the force at the fingertip is a few N and at the thumb tip 2–5 N [estimate]. In grasps that oppose the thumb, the force the thumb can withstand decides the total grasp force (`design.md` B.6).

## 5. Data Exchanged (Interfaces)

| Name | Sender → receiver | Rate | Content |
|---|---|---|---|
| `GraspPlan` | L4 → L3, L2, L1 | Per attempt | `taxonomy_id`, reference joint angles `q_ref[20]`, link mask `b_ref[17]`, wrist target rotation `R_target`, approach direction, pre-shape distance, `force_class`, expected mass `m_hat` and friction `mu_hat`, authority policy, place pose, constraints, list of alternative taxonomy entries |
| `SceneState` | Perception → L4, L2, L3 | Once at start + during approach | Partial point cloud at the start (frozen), object pose (during approach only), support-surface height |
| `CommanderCmd` | L2 → L1, arm | 25 Hz | Source (policy / script / teleop / il), targets `q_h[20]` for **all fingers**, wrist target pose or increment, timestamp. The commander that holds authority emits it without gaps |
| `PhaseState` | L3 → L2, L1 | 25 Hz | Current stage, wrist and finger authority, force class, force-ladder scale `scale`, acceleration feed-forward `gamma_ff`, per-finger mode (LIMIT / HOLD_FORCE), role (FORCE / ANCHOR / PASSIVE) and release request |
| `HandFeedback` | L0 → L1 (→ L2, L3) | 500 Hz target | `q[20]`, `dq[20]`, `effort[20]`; temperature, status and errors at a low rate; tactile `total_force[5]` (if present); IMU acceleration and angular velocity |
| `HandCommand` | L1 → L0 | 500 Hz target | `q_d[20]`, `dq_d[20]`, `tau_ff[20]`. The stiffness (`kp/kd`) is changed only when not holding. `effort_limit` is only raised while holding |
| `FingerState` | L1 → L3 | 25 Hz or more | Per-finger state summary: state, mode, role, contact type (object / self / unknown), lost flag, target-reached flag, limit flag, offset, feedback value and target. The sequencer's conditions are judged from this |
| `FingerEvent` | L1 → L3 | Once when it occurs | `CONTACT_ONSET(i)`, `CONTACT_CONFIRMED(i, k)`, `LOST(i)`, `LOST_CLEARED(i)`, `CONTACT_SHIFT(i)`, `RELEASED(i)`. For logging and immediate reaction |
| `SafetyEvent` | Supervisor → L3 | When it occurs | `THERMAL_WARN`, `THERMAL_URGENT`, `LIMIT`, `STALL`, `CMD_STALE`, `CMD_DEAD`, `COMM_DEGRADED`, `FAULT(code)`, `ESTOP` |
| `ArmEvent` | Arm → L3 | When it occurs | `AT_TARGET`, `SUPPORT_CONTACT` (support contact detected from the force estimate), `ARM_FAULT` |

`q_h` is "the joint target the commander wants", and `q_d` is "the target actually sent after passing through the regulator". If the two are recorded separately, the log shows how much the regulator intervened. The torque-substitute signal fed to the policy is computed from `q_d`.

## 6. Authority Assignment

| Stage | Wrist (arm) | Fingers | Learned policy |
|---|---|---|---|
| P3 pre-shape | Arm path planning | Script (pre-shape). The regulator handles the force cap and collision monitoring | Off |
| P4 approach-and-grasp | Policy increments (via inverse kinematics) | Policy increments. The regulator handles the force cap and the contact decision | **On** |
| P5 grasp confirmation | Script (stop → 10 mm test lift) | Fingers that touched: regulator (force hold). The others: the script holds the posture at the moment of handover | Off (auxiliary output for monitoring only) |
| P6 lift | Script (+z, rotation fixed) | Same as above | Off |
| P7 carry | Script (acceleration-limited trajectory) | Same as above + acceleration feed-forward | Off |
| P8 put-down | Script (protected descent) | Same as above | Off |
| P9 release | Stopped | Script (fully open posture). The fingers that were touching release the force through the regulator's RETURN and go to that target | Off |
| P10 retreat | Script (reverse of the approach) | Script (open posture) | Off |
| RECOVER | Script: if the lifted object may be in the hand, go to a known support and descend; otherwise retreat to the pre-shape | If an object may be in the hand: regulator (force hold) → release; otherwise script (open) | Off |
| SAFE | Script: decelerate and stop. If an object may be in the hand, descend to a known support. If it cannot be put down, stop while holding and call a person | If an object may be in the hand: regulator (force hold) → release; otherwise hold the current target | Off |
| ESTOP | Arm emergency stop | Hand emergency stop (motors off) | Off |

- In every stage, exactly one commander holds authority; there is no state without an owner.
- The reason for using the policy only in P4 is the same as the fourth idea in section 2. The option of letting the policy also move the fingers in the lift and hold segments, as in the GRIT method, is kept for comparison experiments (`design.md` A.6).
- Until force caps per class are included in training, the policy drive is used only with FIRM and POWER. GENTLE is done with scripted closing or teleoperation (`design.md` B.3).

## 7. Execution Structure

- Three processes [design]
  1. **Real-time loop** (L1 + L0 input/output): 500 Hz target. Read state → estimate → finger state machines → supervision → write commands. No dynamic memory allocation and no file I/O.
  2. **Policy loop** (L2): 25 Hz. Build observation → inference (ONNX) → `CommanderCmd`. No GPU needed (actor about 0.5 M parameters) (G-code, estimate).
  3. **Progress loop** (L3, L4, perception, recording): non-real-time.
- Even if commander commands arrive at 25 Hz, L1 runs at 500 Hz. L1 holds the last `q_h` (zero-order hold) and applies the force cap and the finger speed limit. The GRIT simulation also holds the target as it is during one control period (G-code).
- Command-loss monitoring: if no `CommanderCmd` from the **commander that holds authority** in that stage arrives for more than 80 ms (2 ticks), the target is frozen, and above 300 ms it goes to SAFE (procedure in `design.md` C.4). The `PhaseState` issued by the sequencer is watched by the same criterion. In stages where the regulator handles the fingers, the script keeps issuing the wrist target and the finger hold target at 25 Hz [design initial value].
- Latency budget: observation building + inference + transmission finish within one policy period (40 ms). The student policy is trained with randomization of a one-tick action delay and of dropped history (G-code). The closed-loop delay measured by (F) on the first-generation Wuji hand was about 19 ms. The value for our hand is measured anew.

## 8. Proposed Code Layout

```
(repository root)/
  docs/            these documents
  handctl/
    hal/           wuji2 (SDK/ROS 2), position_only, tendon, sim_mujoco
    estimation/    baseline, contact_detector, force_model, load, slip
    regulation/    finger_fsm, force_loop, grip_adaptation, authority
    supervisor/    limits, watchdog, thermal, faults
    commanders/    grit_student (obs_builder, onnx), scripts, teleop, il
    planning/      taxonomy_lib, vlm_planner, place_planner
    sequencer/     phases, recovery
    arm/           wrist_servo (IK), trajectories
    perception/    pointcloud, object_pose, support_plane
    calib/         procedure scripts and result files
    tools/         recording, playback, evaluation
  configs/         hand, force-class and stage parameters (yaml)
  sim/             regression test scenes for grasp-and-carry
```

The layout actually implemented (M1) is smaller: `estimation` is inside `regulation/regulator.py`, the supervisor is the single file `supervisor/supervisor.py`, and the real-hardware driver, the learned policy and teleoperation do not exist yet. The correspondence table is in `../README.md`.

One module has one responsibility, and parameters live only in `configs/`. The `sim_mujoco` implementation makes it possible to run all of L1–L3 without the real hardware.

## 9. What This Structure Does Not Cover

- Manipulation that rotates or regrasps an object within the hand (in-hand manipulation).
- Two-hand coordination, grasping moving objects.
- Collision-avoiding path planning for the arm itself (an existing planner is assumed). The manufacturer also writes that collision detection on the arm side, speed limits and workspace isolation are the integrator's responsibility (W).
- Pushing to move (non-prehensile transport). (F) showed the sequence approach → contact → push → arrival and the arrival criterion (hold for 1 s within 5 cm after entering within 2 cm of the target), so it can be added later as an alternative technique for objects that cannot be grasped.
