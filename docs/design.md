# 02. Design: Stage Sequence, Regulation Method, Control Algorithm Flow

Written 2026-12-01 (incorporates three independent reviews, third revision) · Section F added 2026-12-02 (MuJoCo implementation results) · For the architecture see `architecture.md`; for the sources of the numbers see `references.md`.
Source tags: (G) GRIT, (S) self-sensing hand, (F) Fingers as Legs, (R) Ruka-v2, (W) Wuji. [design] is our decision, [hypothesis] is to be confirmed on the real hand, [estimate] is a rough value.
A "tick" is the policy period of 0.04 s (25 Hz) (G-code).

> **About the hand.** The hand in this project is our own anthropomorphic hand, designed with reference to the Wuji Hand 2.2. Until our own model is finished, the simulation and the interfaces temporarily follow the Wuji Hand 2.2 format: the left hand's joint layout, actuator limits and the manufacturer's simulation model. Where this document names Wuji, it refers to that reference hand and its documentation.

- A. Stage sequence: eleven stages, transition conditions, failure handling
- B. Regulation method: force cap, contact detection, force hold, compensation during carry, release
- C. Control algorithm flow: three loops and pseudo-code
- D. Assumptions this design relies on
- E. Review history and open problems
- F. What came out of the implementation (M1): MuJoCo results, design fixes made after running it, code review

---

## A. Stage Sequence

### A.1 Overall flow

```mermaid
stateDiagram-v2
    direction LR
    [*] --> P0_READY
    P0_READY --> P1_PERCEIVE: checks passed
    P1_PERCEIVE --> P2_PLAN: point cloud obtained
    P2_PLAN --> P3_REACH: plan valid
    P3_REACH --> P4_GRASP: pre-shape reached
    P4_GRASP --> P5_SECURE: grasp established
    P5_SECURE --> P6_LIFT: load test passed
    P6_LIFT --> P7_CARRY: raised 0.10 m, contact kept
    P7_CARRY --> P8_PLACE: above the put-down spot
    P8_PLACE --> P9_RELEASE: support contact detected
    P9_RELEASE --> P10_RETREAT: release done
    P10_RETREAT --> P0_READY: object confirmed in place
    P4_GRASP --> RECOVER: no grasp within 3.6 s
    P5_SECURE --> RECOVER: no force margin
    P6_LIFT --> RECOVER: lost, contact shifted
    P7_CARRY --> RECOVER: lost, contact shifted
    RECOVER --> P1_PERCEIVE: 1 re-approach, 2 re-plans
    RECOVER --> SAFE: count exceeded, put-down failed
    P8_PLACE --> SAFE: no support detected
    SAFE --> P0_READY: person confirms
```

Transitions not drawn in the figure
- Timeout: P4-P7 go to RECOVER, all other stages go to SAFE.
- Command lost (`CMD_DEAD`), urgent overheating (`THERMAL_URGENT`), and contact confirmed in a stage where there should be none (P3, P10): to SAFE.
- Device fault, communication loss, arm fault, emergency stop: to ESTOP from any state.
- Inside RECOVER, SAFE and ESTOP the monitoring above is not applied again (only the ESTOP conditions are an exception). This prevents re-entering the same state and repeating the procedure from the start.

The GRIT episode covers P4 (approach), P6 (lift) and the hold, and the lift starts at tick 90 regardless of contact (G-code). P5 (grasp check) and P7-P10 (carry, put-down, release, retreat) are stages this design adds.

### A.2 Definition of each stage

| Stage | What it does | Exit condition | Time limit | If exceeded |
|---|---|---|---|---|
| **P0 READY** standby and checks | Check diagnostics (temperature, faults, communication response rate). Set mode, stiffness and limits and read them back. Open the hand. Zero the tactile sensors. Measure each finger's signal baseline and noise width σ0 for 2 s | All checks passed | 40 s | SAFE |
| **P1 PERCEIVE** perception | Segment the target object from one RGB-D frame, get a partial point cloud and the support surface height. The point cloud is frozen at this moment | Point cloud quality met | 2 s, up to 3 re-captures | SAFE |
| **P2 PLAN** planning | Compute the grasp type, approach direction, force class, authority policy, put-down spot and pre-shape. Rank the alternative candidates. Set the target within the force the thumb can withstand (B.6) | A reachable, collision-free pre-shape exists | 10 s | Next candidate, SAFE if none |
| **P3 REACH** pre-shape | Move the wrist 0.20-0.35 m from the object surface with the palm facing the object. Fingers in the pre-shape | Wrist error within 1 cm and 5° | Trajectory time + 2 s | SAFE |
| **P4 GRASP** approach-and-grasp | The learned policy moves the wrist and fingers together. The regulator applies the force cap and detects contact | **Grasp established** (A.3) | 3.6 s (90 ticks) | RECOVER |
| **P5 SECURE** grasp check | Hand the touching fingers over to force hold mode (B.6). Confirm with a 10 mm test lift. If it fails, raise the force one step and try again | Test lift passed | 3.5 s per step. 2 steps for GENTLE and FIRM, 3 steps for POWER | RECOVER |
| **P6 LIFT** lift | Wrist +z at 0.1 m/s, rotation and horizontal position fixed, stop at 0.10 m | Wrist raised 0.10 m, grasp kept | 3 s (1 s normally) | RECOVER |
| **P7 CARRY** carry | Move above the put-down spot on an acceleration-limited trajectory. Force hold + acceleration feed-forward | Standby pose above the put-down spot reached | Trajectory time + 2 s | RECOVER |
| **P8 PLACE** put-down | Protected descent at 0.02-0.05 m/s | Support contact detected, then stable for 0.2 s | Descent time + 2 s | SAFE |
| **P9 RELEASE** release | The script sends the finger targets as "fully open posture". Fingers that were touching release the force and open (B.9) | All fingers in MONITOR (= release finished) | 6 s | SAFE |
| **P10 RETREAT** retreat | 0.10 m in the direction opposite to the approach, to the standby pose. Confirm by video that the object is in place | Confirmation done | Trajectory time + 2 s | SAFE (logged) |

Sources of the numbers
- P3's 0.20-0.35 m, palm facing the object, and approach direction above horizontal (elevation angle of about 11° or more): this is the distribution of hand poses at which GRIT starts an episode (G-code). The policy has never started outside this distribution, so the pre-shape is placed inside it.
- P3's finger pre-shape: a posture pulled 20-60 % from a loosely open hand toward the grasp type's reference posture. 60 % of GRIT episodes start this way (G-code).
- P4's 3.6 s: GRIT's 90-tick approach segment (G-code).
- P6's 0.1 m/s (4 mm per tick), fixed rotation and 0.10 m: GRIT's lift script (G-code). GRIT stops at the object height, but on the real hand the object height is unknown, so we decide by the amount the wrist has risen. The GRIT student policy also uses the wrist z rise as a proxy signal (G-code).
- P5's 3.5 s = force settling 1.5 + test lift 0.5 + observation 0.3 + lowering back 0.5 + margin 0.7. P9's 6 s = force release 0.5 + opening (at most 2 rad ÷ 0.5 rad/s = 4 s) + margin 1.5.
- The remaining numbers are [design initial values].

### A.3 Grasp-established decision

The condition for moving from P4 to P5. Both of the following must hold [design].

1. Proximity: the distance from the hand center to the object surface stays below 0.06 m for 5 ticks (0.2 s). This is the same as the basic rule the GRIT student policy uses to decide "approach finished" (G-code. The actual value is meant to be set by automatic calibration).
2. Contact: all fingers in the set the grasp type requires are "touching the object" for 0.2 s.
   - Grasp types where the thumb takes part: the thumb + at least one participating finger.
   - Grasp types without the thumb (e.g. fixed_hook): at least half of the participating fingers.
   - Wrap grasps where the palm takes part: the conditions above + at least three participating links.

"Touching the object" (`confirmed`) means all four of the following: that finger is in REGULATE in the regulator, it is not in the lost state, the contact type is object (the self-contact distinction in B.5), and it is a finger that takes part in the grasp type. A finger that touched once and then slipped off, or one that touched its own palm or another finger, is not counted.

The GRIT student's rule looks at proximity only (the contact condition is switched off as an option). On the real hand the regulator's contact confirmation is more direct evidence, so both are used together.

### A.4 Failure decisions and responses

| Situation | Decision | Response | Source |
|---|---|---|---|
| Empty hand (closed without touching the object) | P4 timeout. Touching the hand itself is not counted as contact, so it ends as no grasp | RECOVER. This happens when a diameter-family grasp type is used on a thin, flat object, so use a fingertip-family type when re-planning | (G) |
| Lost while lifting | From 0.6 s (15 ticks) after the lift starts, the grasp condition (A.3, item 2) breaks | RECOVER | Decision (G-code), response [design] |
| Object does not follow | The grasp condition breaks during the P5 test lift. If the arm has a force estimate, the load does not increase | Lower back 10 mm and raise the force one step | [design] |
| No force margin | About to lift while `at_limit` is on, or all steps used | RECOVER (re-plan): use a grasp type with a larger contact area. Fragile objects are not gripped harder | (G), (S) |
| Lost during carry | The grasp condition breaks | Arm decelerates, then RECOVER | [design] |
| Contact position shift | `CONTACT_SHIFT(i)` (B.5) | In P5 handled as a test failure, in P6-P7 RECOVER | [design] |
| Unexpected contact | `CONTACT_CONFIRMED(i)` in P3, P10 | Arm stops, then SAFE | [design] |
| Fingers snagged on each other | The contact type stays "self-contact" and no grasp is established | P4 timeout, then RECOVER | Failure case in (F) |
| Temperature rise | `THERMAL_WARN`, `THERMAL_URGENT` (B.11) | Shorten the carry or put the object down on the nearest support | (W), (R) |
| Command lost | No command from the commander that holds authority for more than 80 ms / 300 ms | Freeze the target / SAFE | [design] |
| No support detected | Descended to 5 mm below the computed height and no support contact is detected | Stop, then SAFE. The object is not released in mid-air | [design] |
| Device fault, communication loss, emergency stop | `FAULT`, `ARM_FAULT`, `ESTOP` | ESTOP | (W) |

The firmware's joint stall warning is only logged. A joint that is holding an object is in a stalled state under normal operation too [design].

**Principles of RECOVER** [design] (the procedure is the pseudo-code in C.4)
- While the hand might hold an object, the hand is not opened. "Might hold" is taken broadly: after a lift, or if even one finger is in REGULATE (even if a lost notification has arrived), the object is considered held. A lost notification can also arrive because a signal went wrong.
- If any finger is gripping, it must go through the release procedure (release force, then open) before the hand withdraws. The judgment that the hand is empty is trusted only when both the arm's load estimate and the video say so.
- If the object has not been lifted yet, release it in place. If it has been lifted, lower it until support contact is detected, then release it.
- At most 1 re-approach. GRIT also retries once, and its re-approach segment is 40 ticks (1.6 s) (G-code). GRIT retries only when the object is near and has been touched once, and ends in failure if the object is far away. GRIT lets the policy approach again without returning the object and hand, but on the real hand the object may have moved, so we start again from perception.
- At most 2 re-plans. This turns GRIT's controllability claim, "if one grasp type does not work, switch to another", into a sequencer rule (G).
- The student policy's regrasp predictor (it predicts "lost" from joint angles, a torque proxy signal and history, and fires after 10 consecutive ticks) is noted in the code as having many false alarms (G-code). It is not used directly in decisions and is only logged as an auxiliary signal.

### A.5 SAFE and ESTOP

**Principles of SAFE** [design] (the procedure is the pseudo-code in C.4)
- Decelerate and stop the arm. If the hand might hold an object, put it down and release it in the same way as RECOVER. For urgent overheating, use the nearest known support.
- If it cannot be put down (no support detected, no known support), stop while still gripping and call a person. This hold does not exceed `T_hold_max`. If it does, lower the wrist while gripping to just above a known support (computed height + 20 mm) and stop there. After that, the firmware's thermal protection is the last safeguard.
- SAFE always ends in "stopped + person confirms". SAFE is not re-entered from inside SAFE.
- The wrist is handled by a script, the fingers by the regulator (force hold) or a script (hold, open). No state is left without an owner.

**ESTOP**: hardware fault, communication loss, overtemperature stop, a person's emergency stop. The hand's emergency stop call stops the whole hand immediately (W). When communication is cut, the firmware stops the motors and raises a fault (W). The hand's joints are backdrivable, so the object can be dropped when the motors turn off. This cannot be prevented, so the carry path is not routed over people or fragile items [design]. To move again, go through cause removal, then fault clearing, then re-enabling (W).

### A.6 Option: using the policy in lift and hold too

In the original GRIT design the policy also moves the fingers during the lift and hold segments (with the increment scaled by 0.5) (G-code). The default of this design is "the regulator after the grasp is established", but the option below is kept for comparison experiments.

| | Default: regulator holds | Option: policy holds |
|---|---|---|
| P5-P6 fingers | Regulator HOLD_FORCE | Policy increment × 0.5, regulator applies only the force cap |
| Stage input given to the policy | Always "approach" | Approach, then lift, then hold |
| Advantage | Force is explicit; the policy is not used in a situation it has not seen (wrist motion) | As learned; regrasping while lifting stays alive |
| Catch | No regrasping | First the problem of a tick-based stage flag leaking into the student observation (pipeline.md section 2.3) must be solved. The carry (P7) is the regulator anyway |

---

## B. Regulation Method

### B.1 What is regulated and the knob for it

| Target | Knob | When |
|---|---|---|
| Force at the moment of contact | Force cap (which is also the cap on closing speed) | P3-P4 |
| Magnitude of the held force | Per-finger force target (class, ladder, load) | P5-P8 |
| Margin during carry | Acceleration feed-forward, arm acceleration limit | P7 |
| How the object is released | Force release time, opening speed | P9 |
| Temperature and time | Holding time, force class | Always |

The GRIT policy has no grasp force target. The only force-related terms in the reward are a loose tolerance on the total force on the object and a termination condition for excessive pressing, and converted they are far too large for the real hand (G-code, the unit conversion is an estimate). So the magnitude of force is entirely the responsibility of the regulator in this section.

**The physics the regulator uses.** In joint impedance control (MIT mode), when a finger is stopped by the object, the joint torque is `K × (target angle − measured angle)` (`K` is the effective joint stiffness, for the static state). We call this amount by which "the target is ahead of the measured angle in the closing direction" the **offset**.
- Putting a cap on the offset puts a cap on the static torque.
- In free space the offset sets the finger speed (in balance with damping). So the offset cap is also a cap on the closing speed, and it also bounds the torque at the moment of blocking, `damping × approach speed`. This is how (S)'s "close slowly for gentle, close fast for tight" relation appears under impedance control.
- The impact at the moment of contact and the damping term are outside the static relation. They are handled by the closing speed limit and the firmware effort cap.
- Torques smaller than the joint friction cannot be handled this way. If you push that weakly, the finger does not move even in free space and cannot be told apart from "blocked". Forces below the friction level need fingertip tactile sensing (B.5).

### B.2 What is fixed for each finger

| Symbol | Meaning | How it is set |
|---|---|---|
| `u_i` | Closing direction of finger i (unit vector in the finger's 4-joint space) | The normalized direction toward the grasp type's reference posture, `(q_ref,i − q_open,i)`. If its magnitude is below 0.05 rad (a finger that does not take part), the finger's default flexion direction `u_flex,i` [design] |
| `σ_j` | Closing sign of joint j | `sign(u_ij)`. A joint with `|u_ij| < 0.2` (mostly abduction) is treated separately as a "side joint" |
| `K_j` | Effective joint stiffness [N·m/rad] | Calibration C5. Not changed from P4 to P9 (B.10) |
| `c_i` | Joint friction torque seen along the closing direction | Calibration C2 |
| `ℓ_i` | Torque that 1 N of fingertip force produces along the closing direction (acts as the arm length) | Hand kinematics. Computed assuming the contact is at the grasp type's reference contact point (center of the fingertip pad) |
| `role_i` | FORCE (follows the force target), ANCHOR (support), PASSIVE (does not take part in the grasp) | A finger in the grasp type mask is FORCE. In a grasp type where the palm does not take part, the thumb is ANCHOR (B.6). A finger outside the mask is PASSIVE: even when it touches, it does not follow a force target and only holds its posture |
| `τ_max,j` | Joint torque cap | By class (B.4). The ANCHOR, however, from the moment it enters force hold mode, is at 70 % of the joint torque limit regardless of class |
| `Δ_max,j` | Offset cap | `τ_max,j / K_j` |
| `q_open` | Target when releasing | The fully open posture. Not the pre-shape (20-60 % closed) |

(S) regulated only the MCP joint and let PIP-DIP follow at a fixed ratio. For a hand whose joints are all independent, the grasp type's reference posture sets this ratio (the closing direction) [design].

### B.3 Force cap: always on in every state

Whoever the commander is and whatever state the finger is in, the target `q_d` that is sent goes through the following.

```
for each joint j:
    Δ_j = q_cmd,j − q_j                        offset of the target about to be sent this tick
    closing joint (|u_ij| ≥ 0.2):  σ_j·Δ_j ≤ Δ_max,j     limit the closing side only, opening side unchanged
    side joint   (|u_ij| < 0.2):   |Δ_j| ≤ Δ_max,j        limit both sides
    q_d,j = q_j + Δ_j
```
- This is a safeguard that sits before sensing. Even if contact detection is late or wrong, the static torque does not exceed the cap. The same value is also applied to the firmware effort cap (with 20 % margin). Even if the regulator stops, the firmware-side cap remains.
- The cap does not block the opening direction. Release and opening always work.
- In GENTLE this cap makes the fingers close slowly even in free space. This is intended. The closing distance is reduced by placing the pre-shape close to the object [design].
- The torque proxy signal fed to the policy is computed from the `q_d` actually sent, not from the commander target `q_h` (C.2). In simulation too it is computed from the clipped target (G-code).
- From the policy's point of view, this cap is "the actuator's torque limit has been lowered". The policy was trained at a single limit, so class-dependent limits must be put into training (item 9 of pipeline.md section 2.3). Until then, policy-driven closing is used only in FIRM and POWER, and GENTLE is done with scripted closing or teleoperation [design].

### B.4 Force classes

| Class | Use | Force target per finger | Joint torque cap (FORCE fingers) | Deformation allowance `d_def` | Ladder |
|---|---|---|---|---|---|
| GENTLE | Fragile or light objects | About 0.5 N (estimate from S) | Torque corresponding to 2 times the target | 0.10 rad | 1 → 1.5 |
| FIRM | Ordinary objects, a few hundred g | About 1 N (S) | Torque corresponding to 2 times the target | 0.25 rad | 1 → 1.5 |
| POWER | Heavy objects, wrap grasps | Computed from the friction formula (B.7) | 70 % of the joint torque limit | 0.50 rad | 1 → 1.5 → 2.25, up to the cap |

- The conversion from force to torque uses `ℓ_i`. If the contact is on a different segment, the same torque becomes a different force. (S) also wrote that to estimate force numerically one must know which segment is touching. So **the torque cap is the only reliable limit**, and the force target is an approximation.
- The 0.5 N and 1 N in the table are values (S) estimated in a continuous task (about 0.5 N for gentle, about 1 N per finger for a tight grasp). The remaining numbers are [design initial values].
- If a class's force target is smaller than the force corresponding to twice the joint friction, that class cannot be used without tactile sensing (B.1). Check with calibration C2.
- If `K_j` has not been calibrated yet, force cannot be set by offset. In that case the classes are only roughly separated by the firmware effort cap [design].
- The closing limit during force hold `D_cap` = 1.5 times the target offset (`g · target torque / K`) + `d_def`. It is not a fixed angle, because a lower stiffness needs a larger offset for the same force. If the object disappears, the finger closes by the offset it was carrying and then stops. That this jump is larger when the stiffness is lower is a property of gripping like a spring [design].

**Two paths for setting the class** [design]
- Explicit path (autonomous operation): the planning stage sets the class and sends it down. The learned policy does not adjust its closing speed to the class, so the class cannot be read from the speed.
- Implicit path (teleoperation): if no class is given, it is set from the speed at which the person was closing. If the average speed at which the commander target moved in the closing direction during the 0.3 s before contact onset is slower than 1 rad/s it is GENTLE, if faster it is FIRM. Grip slowly for gentle, grip fast for tight. This is the idea of (S) for specifying force without a haptic device.

(S) had only a spring signal in the hand, so it read the closing speed from the rate `k` at which that signal rises right after contact. `k` reflects the speed of closing, not the stiffness of the object: across eight samples from hard plastic to very soft silicone, a single threshold told slow from fast correctly 95 % of the time, and eleven of the twelve errors were the safe-side error of reading fast as slow (350 ms window after contact, offline; above 90 % from 220 ms). The speed ranges in the experiment were 18-30 °/s for slow and 90-120 °/s for fast. In our architecture the speed of the commander target is directly known, so we use that, and the boundary of 1 rad/s (about 57 °/s) is placed between the two ranges. If a continuous-valued signal is available, `k` is also computed, logged and compared. On a hand that only accepts position commands, (S)'s method is used as is (GENTLE if `k < k*`).

### B.5 Contact detection and the finger state machine

```mermaid
stateDiagram-v2
    direction LR
    MONITOR --> DETECT: onset
    DETECT --> MONITOR: noise, or timeout without confirmation
    DETECT --> REGULATE: confirmed
    REGULATE --> RETURN: release requested
    RETURN --> MONITOR: unloaded and opened, or opening stopped
```

**Channels of contact evidence**

| Channel | Value | Condition |
|---|---|---|
| 1. Fingertip tactile | `s_i = total_force_i` [N], continuous value | A tactile module is fitted and online (W). Only for grasp types that grip with the fingertips |
| 2. External torque estimate | `s_i = Σ_j u_ij · τ_ext,j` [N·m], continuous value. `τ_ext,j = τ_j − (I_j·ddq_j + b_j·dq_j + c_j·sign(dq_j) + g_j)` | When a free-motion model (calibration C2) exists. `τ_j` is the joint effort converted to torque with a per-joint coefficient |
| 3. Stall | True/false: the applied torque in the closing direction `τ_app,i` is larger than `τ_on,i`, the closing speed is smaller than `v_eps`, and the joint is not at its limit, continuing for more than `T_rise` (0.1 s) | Always possible. No model needed |

- `τ_app,i = Σ_j u_ij · K_j · (q_d,j − q_j)`: the torque being applied in the closing direction. It is known from the command that was sent, not from a sensor value.
- `τ_on,i` is `2·c_i` (twice the friction) at first. Once that finger has reached its target in force hold, it is raised to `max(2·c_i, half the target torque)`. Right after the handover the torque being applied can be far smaller than the target, so basing it on the target from the start would wrongly judge that a finger that is gripping has lost the object. Calibration checks that "applying `2·c_i` makes the finger move in free space at more than four times `v_eps`" [design].
- `T_rise` is set longer than the time the servo takes to start following the target (about 0.09 s). Right after the target jumps, the torque rises first and the speed follows, so this is to avoid reading that moment as a stall.
- **The joint effort is not used as the contact signal as is.** Under impedance control the current only follows the commanded torque, so even in free space the current changes a lot when the target jumps by 0.2 rad in one tick. What reveals contact is the fact that "torque is applied but the finger does not move". Channel 2 extracts that difference with a model, and channel 3 looks at it without a model [design].
- (S) reported that estimating force from servo current is much worse than the spring (mean static explained variance 23 % versus 94 %). That hand has position-controlled servos and a Bowden cable structure. How good channel 2 is on a backdrivable direct-drive hand is checked with calibration C3 [hypothesis].

**Contact onset and confirmation (MONITOR, DETECT)**
- For the continuous-value channels (1, 2), (S)'s detection logic is used.
  - Baseline `s̄ ← (1 − α)·s̄ + α·s`. It is updated in MONITOR, only when the finger is not stalled. This follows slow changes (posture, creep, preload) but keeps the baseline from swallowing a slowly pressing contact. On a hand where stall cannot be known (position type), as in (S), it is always updated in MONITOR.
  - Threshold `δ = max(κ_σ·σ0, δ_min)`.
  - Onset: `s − s̄ > δ`. At this point `t_o` and `s_o` are stored.
  - Noise: `s − s̄ < δ/2`.
  - Confirmed: `s − s_o > s_c` and `t − t_o ≥ T_min`.
- With channel 3 only: onset = stall becomes true (including the `T_rise` persistence), confirmed = still true for `T_min` after that, noise = false.
- If DETECT is not confirmed by the time `T_w` (0.35 s) has passed: for a tactile channel, it is treated as confirmed if `s − s̄ > δ` still holds (the case of continued light touch). For the torque estimate channel, it is confirmed **only if stall is also true**. Otherwise return to MONITOR and reset the baseline to the current value. This is so that a long-lasting model error is not mistaken for contact.
- `T_min` is 0.12 s for channels 2 and 3 and 0.04 s for channel 1 [design].

**Contact type.** At the moment of confirmation, it is decided in the following order [design].
1. If the closing-side travel has gone more than 0.6 rad past the grasp type's reference posture, it is self-contact. This is the case of closing all the way on an empty hand. (0.6 rad is the reference posture deviation GRIT allows for participating fingers (G-code).)
2. If the blocked link is inside the object point cloud's convex hull inflated by 3 cm, it is object contact. When a thin object is pinched, the two fingertips come closer than 5 mm to each other, so this check is done before item 3 below.
3. If the distance between that link and the palm or another finger, computed with the hand model, is within 5 mm, it is self-contact.
4. Otherwise "unknown".

Only object contact counts for grasp establishment. Once contact is judged to be object contact, it is not changed to self-contact while gripping (the only exception is when links interpenetrate in the hand model). The case where an empty hand closes fingertip to fingertip at the very place where the object was is not filtered out by this order. It must be caught by the load check of the test lift or by the video check (item 9 in D).

**Whether there is contact while gripping (REGULATE)**
- `present_i` = stall (channel 3) is true, or the fingertip tactile shows contact. Channel 2, which depends on a baseline, is not used here. Over a long grip, the model and the baseline drift with temperature and posture.
- The meaning is simple. While gripping, the finger is "pushing with the target torque and standing still". If the object slips away, the finger that was loaded like a spring unwinds in the closing direction, reaches its own target, and the pushing torque disappears.
- `LOST(i)`: if `present_i` is false for `T_lost` (0.2 s), it is notified **once**. If it becomes true again, `LOST_CLEARED(i)`. While lost, `D` is not increased further. The state is not changed and the decision is made by the sequencer. Right after the handover to force hold, a finger is not judged lost until it has reached its target once.
- `CONTACT_SHIFT(i)`: notified when, in a grasp type that grips with the fingertips, the fingertip tactile has gone off while stall continues, or when the ratio of the external torque between joints rotates by more than 30°. This is because when the contact moves to a different segment, the same torque becomes a different force [design].

**Behavior by state**

| State | Target sent (the cap in B.3 always applies) | Exit condition |
|---|---|---|
| MONITOR | Commander target `q_h` | Onset → DETECT |
| DETECT | Commander target `q_h` | Noise → MONITOR. Confirmed → REGULATE. Handling after `T_w` as above |
| REGULATE / LIMIT (PASSIVE fingers are always in this mode) | Commander target `q_h` (the commander keeps moving) | The sequencer switches the mode to HOLD_FORCE, or release requested → RETURN |
| REGULATE / HOLD_FORCE | `q_c + D·u` (the regulator holds the force, B.6) | Release requested → RETURN |
| RETURN | After releasing the force, a ramp that opens toward `q_h` (the script's `q_open`) | No contact + (reached `q_h`, or the opening motion has stopped for 0.3 s) → MONITOR, `RELEASED` notification |

- The skeleton of states and transitions is Table I of (S). What is added [design]: the two modes of REGULATE, the time limit of DETECT, the contact type, the state summary, and the conditions of RETURN.
- RETURN's "opening motion stopped" is for when the fully open posture cannot be reached because it is blocked by a support or a handle. If there is no closing-side contact and it opens no further, it is regarded as released.
- The regulator continuously outputs a per-finger state summary `FingerState` (state, mode, role, contact type, lost flag, `at_setpoint`, `at_limit`). The sequencer's conditions are judged from this summary. Missing one notification does not throw off the decision.
- While it holds authority, the commander keeps sending `q_h` for **all fingers** at 25 Hz. In P5-P8 the script sends "keep the target at the moment of handover", and in P9 it sends "fully open posture". This prevents a finger that has not touched, or one that has just been released, from going back to an old policy target and gripping again.

### B.6 Force hold

In P4 → P5 the sequencer switches the mode of the touching fingers from LIMIT to HOLD_FORCE.

**Handover without a jump.** At the moment of switching, the target that was being sent just before is taken over as is.
```
D   ← clamp( u · (q_d_prev − q), 0, D_cap )     closing offset currently applied
q_c ← q_d_prev − D·u                            this way q_c + D·u = q_d_prev
D_n ← D / g                                     g = scale · γ_ff  (below)
```
The posture at the time contact was confirmed is not used. The policy may have closed further since then, and going back to the old posture would open the finger instead. While in LIMIT mode the regulator recomputes these values every tick, and at the moment contact is confirmed it also sets the initial values with the same formula. So the handover has no jump whenever it takes place.

**Feedback quantity `y` and target `y_ref`.**

| | Feedback quantity `y` | Target `y_ref` (value with no acceleration) | When it applies |
|---|---|---|---|
| 1 | Fingertip tactile force [N] | The class's force target | A tactile module is fitted, the grasp type grips with the fingertips, and the tactile sensor actually shows contact |
| 2 | Applied torque in the closing direction `τ_app` [N·m] | The class's force target × `ℓ_i` | A hand driven with impedance (our hand) |
| 3 | Signal increase `x = s − s̄` | `m · (δ + s_c)`, `m = 1` (GENTLE) or `m_fast` (FIRM) | A hand that only accepts position commands. (S)'s rule as is |

- Number 1 must not be used for wrap grasps. If the contact is on a different segment, the fingertip tactile is 0, and feeding that back makes the finger keep closing up to its limit. The GRIT grasp type table has an entry that marks whether a type is a fingertip-contact type (G-code).
- Number 2 is a value known from the command side. That it equals the target says nothing about the object. Only when "pushing with the target torque, and standing still" both hold is the object gripped. So `at_setpoint` includes the standing-still condition, and the evidence of a grasp comes from the test lift (B.7).
- The `δ + s_c` in number 3 is the signal change at the moment contact is confirmed. GENTLE holds "the lightest grip the detector can distinguish", and since each channel is defined in its own units it can be used without force calibration (S).

**Finger with the FORCE role**
```
g      = scale · γ_ff                            scale: force ladder,  γ_ff: acceleration feed-forward (B.8)
target = g · y_ref
e      = target − y
if |e| > e_db, and not (reached the target once and is now lost), and not (cap is active or D is at D_cap and would increase further):
    D_n ← max( 0, D_n + (Ḋ_max / g) · sat(e / target, ±1) · dt )
D      = min( D_n · g, D_cap )
q_cmd  = q_c + D·u                               then goes through the cap in B.3
```
- This has the same form as (S)'s Eq. 5 (a speed command proportional to the error, dead band, saturation). The error is divided by the target so that it is independent of units.
- `D_n` is the offset at `g = 1`. When `scale` or `γ_ff` changes, `D` follows immediately at the same ratio (feed-forward), and when they return to the original value `D` returns exactly. This is because in a blocked finger the force is proportional to the offset.
- Inside the dead band `D_n` stands still and the finger is a spring centered on `q_c + D·u`. If the object disappears, the finger goes only that far and stops, and any further closing is at the speed `Ḋ_max` and only up to `D_cap`.
- While the cap is active or `D` is at `D_cap`, `D` is not increased further (prevents integral windup). Decreasing is allowed.
- `at_setpoint`: `|e| ≤ e_db` and the finger standing still, continuing for `T_settle` (0.2 s).
- `at_limit`: the cap is active and it would increase further, or `D = D_cap` continuing for `T_settle`.
- Lowering the force is less accurate than raising it. Because of friction, the force comes out as predicted only in the raising direction (S). If the force must be lowered accurately, a procedure of releasing slightly more and then raising to match can be added. It is not in the basic algorithm.

**Finger with the ANCHOR role (mainly the thumb)**

While the opposing fingers match the force as FORCE, the thumb takes their sum and withstands it. The thumb must not back off because "the force is too large", and if both sides chase a force target, the object is pushed to one side when the targets do not match [design].
```
F_sum   = Σ (FORCE fingers that are not lost)  force being exerted now         min(target, actual) converted to force [N]
D_ff    = F_sum · ℓ_a / K_a                         offset applied when supporting that sum
D       ← toward D_ff at the speed Ḋ_max (limit is the support's offset cap Δ_max)
q_cmd   = q_c + D·u_a                               then goes through the cap in B.3 (70 % of the joint torque limit)
```
- If the offset for the force to be supported is applied in advance, then when the force arrives the thumb stays near its posture at handover, `q_c`. Even with a low stiffness the object is not pushed far toward the thumb.
- The thumb's cap is **not the class cap.** The thumb has to take the sum of several fingers, so applying the class cap of a single finger would push it back. The thumb gets 70 % of the joint torque limit. The force on the object is limited by the caps of the FORCE fingers (the thumb only supports). This cap is used only after entering force hold mode. During approach the class cap is also applied to the thumb. Otherwise the thumb would push much harder than the class at the moment of contact.
- Only the force that non-lost fingers are actually exerting goes into the sum. If the targets of a finger that has slipped away and lost the object, or one stuck at the cap, were included, the thumb would push harder than the remaining fingers and the object would be pushed away inside the hand.
- If the thumb's cap is active (`at_limit[thumb]`), the sum of the fingers has exceeded the force the thumb can withstand. The sequencer does not raise the ladder any further. The planning stage (P2) also does not set a target whose `F_sum` exceeds 1/1.2 of the thumb limit.
- Estimated from the thumb joint torque limits of the manufacturer's model (CMC 0.6, MCP and IP 0.3 N·m) and rough segment lengths, the force the thumb tip can withstand is on the order of 2-5 N [estimate]. With a friction coefficient of 0.5 and a safety factor of 1.5, this means the weight that can be lifted with an opposed grip is about 0.15-0.35 kg. Objects heavier than that are planned as wrap grasps that use the palm as the support. The actual value is obtained with calibration C8.
- In a wrap grasp where the palm takes part, the palm is the support, so the thumb is also FORCE.
- For a hand that only accepts position commands, it is enough to leave the support finger holding its position in place.

### B.7 Required force and the "ladder"

The sum of normal forces needed when gripping with opposing contacts (the sum on the finger side; the thumb supports with the same magnitude):
```
F_sum ≥ SF · m · |a − g| / (2 · μ)          g: gravity acceleration vector, a: hand acceleration vector
```
Example: a 220 g bottle, μ = 0.5, safety factor 1.5. About 3.2 N when held still, about 3.9 N when accelerating upward at 2 m/s². With four fingers that is 0.8-1 N per finger and 3.2-3.9 N for the thumb. This is the same size as the value (S) estimated when gripping a bottle of the same weight tightly (about 1 N per finger, more for the thumb). This weight reaches the upper end of the thumb limit estimated above.

`y_ref` is set to the value at rest. The additional share needed during acceleration is multiplied in by `γ_ff` (B.8). The two are not counted twice.

When the mass is unknown, it is found with the ladder [design]. `scale` starts at 1.
1. Force settling: wait up to 1.5 s for `at_setpoint` or `at_limit` to turn on in all FORCE fingers.
2. Test lift of 10 mm (0.02 m/s, 0.5 s), then observe for 0.3 s.
3. Pass condition: during that time the grasp condition (A.3, item 2) stays true and there is no `CONTACT_SHIFT`. If the arm has a force estimate, the load must have increased by more than `w_min` (prevents passing with an empty hand).
4. If it fails, lower back 10 mm, and if no finger has `at_limit` and steps remain, raise `scale` by a factor of 1.5 (not beyond the class's cap ratio) and return to 1.
5. If all steps are used or there is no margin, RECOVER (re-plan). For fragile objects the cap is not exceeded.

`scale` is sent by the sequencer in `PhaseState`. The regulator recomputes the target with the received value.
If the arm has a force estimate (a wrist force sensor or joint torques), the load is read directly in the test lift to fill in `m`, and the target is set with the formula above.

### B.8 Compensation during carry

```
γ_ff(t) = | a_plan(t + t_lead) − g | / | g |      a_plan: acceleration of the planned wrist trajectory (world frame)
```
- It is multiplied in `t_lead` (0.1 s) before the acceleration starts. The force loop is slow and cannot follow an acceleration segment shorter than 1 s by feedback. The trajectory is known in advance, so it is done by feed-forward [design].
- The hand IMU is used only for confirmation. At rest the accelerometer reads a magnitude of `|g|`, so `γ_imu = |f_imu| / |g|` is the actual factor (independent of the coordinate frame). If it differs from the planned value by more than 0.3, it is an unexpected acceleration and the arm decelerates [design].
- The arm acceleration limit is tied to the class: GENTLE 1 m/s², FIRM 2 m/s² [design initial values]. Moving slowly instead of raising the force suits fragile objects.
- In wrist rotation (e.g. pouring) the gravity direction changes relative to the hand. The gravity term `g_j` of the free-motion model must be a function of the palm posture. (S) held a 220 g bottle in FIRM while tilting it by about 90° and bringing it back upright.
- Slip: it is hard to know tangential force and slip from joint signals alone. (S) also wrote this as a limitation. So **slip detection is not promised.** The response is, in this order: (1) a margin in force and an acceleration limit, (2) detection of a sudden change in the resultant force if a tactile module is present [hypothesis], (3) `LOST` and `CONTACT_SHIFT`, (4) checking the object position by video (when visible).

### B.9 Put-down and release

**Support contact detection (P8).** The object is released only when one of the following is present.
- The upward force in the arm's force estimate (wrist force sensor, joint torque) exceeds a threshold. This is the default [design].
- Hand-side signals: a deceleration shock on the hand IMU, a collective change in the finger signals (the object is pushed up in the hand as it touches the support) [hypothesis].

The computed height (support surface height + gripped height) only decides where the descent stops; it is not grounds to release. If the hand descends to 5 mm below the computed height and no contact is detected, it stops and goes to SAFE. The object is not released in mid-air.

**Release (P9)**
1. The sequencer hands finger authority to the script. The script target is `q_open` (fully open posture).
2. A finger that was touching goes to RETURN: it brings `D` down to 0 over `T_unload` (0.5 s). It is not brought down with the force loop. It does not need to be accurate while releasing, and (S)'s step down took 5.3 s to settle.
3. Then it opens toward `q_open` at 0.5 rad/s.
4. When there is no closing-side contact and it has reached `q_open` or the opening motion has stopped for 0.3 s, it returns to MONITOR and notifies `RELEASED`. The detector is armed again.
5. When all fingers are in MONITOR, the sequencer goes to P10. A finger that never touched is in MONITOR from the start.

In teleoperation, release is recognized only when the person's hand stays open for longer than `T_open`. This is to tell it apart from a brief opening caused by tracking noise or occlusion (S). In autonomous operation the sequencer requests it explicitly, so this delay is not needed.

### B.10 Rules for changing stiffness and caps

| Segment | Stiffness `K` | Effort cap |
|---|---|---|
| P0-P3 | Low (safe even on collision) | Low |
| Switch before P4 starts | Operating value | Class cap of all fingers + 20 % |
| At the start of P5 | Unchanged | Only the support fingers (ANCHOR) raised to 70 % of the joint limit + 20 % |
| P4-P9 | **Operating value as is** | Otherwise unchanged. Only raising is allowed |
| After P9 ends | To low | To low |

- Stiffness is not changed while gripping. Force hold carries an offset, so if the stiffness changes, the force changes immediately by that ratio.
- While gripping, the effort cap is only raised. Lowering it below the torque currently being exerted cuts the force off.
- If the stiffness must be changed anyway, readjust with `D_n ← D_n · K_old / K_new`, recompute `Δ_max`, and make the change over at least 0.2 s.
- The "operating value" is a value matched to the simulation (C.7). The kp and kd of MIT mode have no defined physical units (W), and the conversion factor between effort in A and N·m differs for each joint (W). So the effective stiffness and the factors are obtained by calibration (C5).

### B.11 Temperature and time

- Above 85 °C the firmware starts reducing the current cap, at 95-100 °C only 0.1 A is left, and above 100 °C it cuts the motor output (W). The documentation states that the value read is the joint MCU temperature, not the motor temperature. The windings can be hotter.
- `THERMAL_WARN`: 80 °C, or when the temperature rise rate predicts that 85 °C will be reached within the remaining put-down time [design]. During a carry, change the destination to the nearest known support and put the object down. If it starts at 85 °C, the force begins to drop within the few seconds of the put-down.
- `THERMAL_URGENT`: 85 °C reached while the hand might hold an object. Go to SAFE and put the object down on the nearest known support.
- Temperature is not watched only as an event. Before gripping starts (P3 → P4) and before lifting (P5 → P6) the value itself is checked, and at 80 °C or above the hand does not grip and does not lift. If a warning passes once during the approach, the object would be lifted with a hand whose current is already being reduced [design].
- A task that needs a long hold is planned as a wrap grasp (the shape provides the support), and fingertip pinches are used briefly [design].
- Over a long grip the torque coefficient changes a little with temperature. This design does not compensate for it. As here, the joint torque cap (firmware) is the only reliable limit.
- The comparison table in (R) has an internal test note that the Wuji hand was thermally output-limited after about 40 minutes of continuous operation. Our own values are obtained with a sustained test on the real hand (pipeline.md section 3).

### B.12 Per-finger authority policy

| Policy | Content | Use | Source |
|---|---|---|---|
| Per finger | Only the touching fingers go to REGULATE, one after another | Default for P4 in autonomous operation. Each finger touches at a different time | [design] |
| Whole hand | When contact is confirmed on any channel, the whole hand is taken over. Fingers that have not touched yet keep the target at the moment of takeover (`held`). Such a finger does not get contact confirmation until it actually touches | Fragile objects in teleoperation. In autonomous operation only after the grasp is established | (S) |
| Ulnar hold | Middle, ring and little fingers grip and hold, thumb and index go to the commander | Manipulating something else while gripping one object | (S) |
| Grasp type mask | Only the participating fingers are contact targets, the rest are PASSIVE | Grasp-type-conditioned grasping | (G) |

If "whole hand" is used in P4, the remaining fingers freeze at the first contact and the grasp-established condition cannot be met. So "per finger" is used for the autonomous approach. The authority policy is computed every tick before the state machine.

### B.13 Initial parameter values

| Symbol | Meaning | Initial value | Basis |
|---|---|---|---|
| Baseline measurement | Time to measure mean and standard deviation at start | 2 s | (S) |
| `α` | Baseline tracking coefficient | So that the time constant is 1-2 s | [design] no number in the paper |
| `κ_σ`, `δ_min` | Contact onset threshold | 5, matched to channel noise | (S)'s offline decision is 5σ |
| `s_c` | Extra rise needed for confirmation | 2·δ | [design] no number in the paper |
| `T_min` | Minimum duration for confirmation | Tactile 0.04 s, torque estimate and stall 0.12 s | [design] (S)'s example confirms within 0.17 s |
| `T_rise` | Duration needed for the stall decision | 0.1 s | [design] servo response about 0.09 s (simulation value in G-code) |
| `T_w` | DETECT time limit | 0.35 s | (S)'s upper limit of the decision window |
| `τ_on`, `v_eps` | Torque and speed thresholds of the stall decision | `max(2·c, half the hold target)`, 0.05 rad/s | [design] |
| Self-contact | Distance between links / excess over reference posture | 5 mm / 0.6 rad | [design] / allowed deviation in (G-code) |
| Object contact region | Width by which the point cloud convex hull is inflated | 3 cm | [design] |
| Closing speed boundary | GENTLE/FIRM in teleoperation | 1 rad/s, average over the preceding 0.3 s | [design] between (S)'s slow 18-30 °/s and fast 90-120 °/s |
| `k*`, `m_fast` | Load-speed boundary of the position-type hand, FIRM multiplier | Set by calibration, 2 | (S), [design] |
| `e_db` | Force dead band | 10 % of the target | [design] |
| `Ḋ_max` | Speed limit of the force loop | 0.3 rad/s | [design] (S)'s "slow closing" is 18-30 °/s |
| `d_def` | Width allowed for further closing due to object deformation after contact | GENTLE 0.10 / FIRM 0.25 / POWER 0.50 rad | [design] |
| `D_cap` | Closing limit during force hold | 1.5 times the target offset + `d_def`. For support fingers, the offset cap `Δ_max` | [design] |
| `T_settle` | Duration of the reached and limit decisions | 0.2 s | [design] |
| `T_lost` | Contact loss decision | 0.2 s | 5 ticks in (G-code) |
| `T_unload`, opening speed | When releasing | 0.5 s, 0.5 rad/s | [design] |
| `T_open` | Release delay in teleoperation | Set by operator tests | no number in the (S) paper |
| `t_lead` | Acceleration feed-forward lead | 0.1 s | [design] |
| `w_min` | Load that must increase in the test lift | 30 % of the expected weight, at least 0.3 N | [design] |
| `T_hold_max` | Limit for waiting while gripping in SAFE | 60 s. To be set again after calibration C7 | [design] |
| Finger speed limit | Rate of change of `q_d` in MONITOR and DETECT | 5 rad/s (the maximum the policy outputs) | (G-code) |
| Wrist motion per tick | Upper limit when policy-driven | 0.015 m | (G-code) |
| Finger increment per tick | Upper limit when policy-driven | 0.2 rad | (G-code) |
| Lift | Speed / height / target lead limit | 0.1 m/s / 0.10 m / 0.04 m | (G-code) |
| Command lost | Freeze / safe action | 80 ms / 300 ms | [design] |

---

## C. Control algorithm flow

### C.1 Three loops

```
event     PLAN ------------------------------------------------ (once per attempt)
            |
25 Hz     SEQUENCER tick -> COMMANDER tick (policy or script) --> CommanderCmd
            |  40 ms                                                  |
500 Hz    |R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|R|   20 regulator ticks per commander tick
            read -> evidence -> authority -> finger FSM -> force cap -> supervisor -> write
1 kHz     firmware: FOC current loop, joint impedance law
```

The commander speaks once and the regulator runs twenty times. The commander handles "where to" slowly; the regulator handles "how hard" quickly.
In each stage exactly one commander holds authority, and it keeps sending the targets of the wrist and of **all fingers** at 25 Hz.

### C.2 Commander tick (25 Hz)

```
on commander tick:
  P4 (policy):
    obs  = build_observation()            # see the table below. torque proxy uses q_d (sent), not q_h
    a    = policy(obs)                    # 29 values in [-1, 1]: 3 + 6 + 20, deterministic tanh(mean)
    q_h  = clamp(q_meas + 0.2 * a[9:29], joint_range)          # relative to the MEASURED angle
    p_w  = p_meas + R_meas @ (0.015 * a[0:3]) * c_track         # wrist-local delta
    R_w  = R_meas @ slerp(I, rot6d_to_R(a[3:9] + bias), 0.03)
  P5..P8, and set-down in RECOVER / SAFE (script):
    q_h  = q_d latched at the hand-over    # fingers not in contact keep their posture
    wrist target from the phase script (hold, test lift, lift, trajectory, descent)
  P9, and release in RECOVER / SAFE (script):
    q_h  = q_open                          # fully open
  P3, P10, back-off (script):
    q_h and wrist target from the script
  send CommanderCmd(source, q_h, wrist_target)
```
- The layout and scale of the policy action are exactly as in the GRIT code: wrist translation 3 (in wrist coordinates, 0.015 m per tick), rotation 6 (6-dimensional rotation residual, interpolated at 0.03), fingers 20 (0.2 rad per tick) (G-code). The "rotation 3 + reserved 3" in the document (ENV.md) differs from the code.
- `c_track`: wrist tracking correction factor. A code comment says that the simulated wrist is pulled by a soft constraint, so only about 25 % of the commanded motion is realized in one tick (G-code, estimate). If a real arm follows the command 100 %, the hand would move about four times faster than in training. So the realization rate is measured in simulation and the arm-side response is matched to it [hypothesis].
- Inference uses the deterministic output, the mean passed through tanh (G-code).

How to build the student-policy observation on the real hand (based on the observation layout in the G-code; 1476 values for Wuji):

| Term | Width | How to build it on the real hand | When it is live |
|---|---|---|---|
| Vector from fingertips / links to the nearest object point | 48 + 3 | Object surface points and hand kinematics. Wrist coordinates | Only during approach |
| Wrist rotation error | 6 | Difference between the hand's center axis and the target rotation | Always |
| Link height (relative to the support surface) | 17 | Kinematics + support surface height | Always |
| Object pose change | 6 | – | Always 0 |
| Joint angles / taxonomy error / link mask | 20 / 20 / 17 | Encoders, `GraspPlan` | Always |
| Contact channels, object contact force | 64 + 1 + 1 | – | Always 0 |
| Torque proxy | 20 | Target angle actually sent `q_d` − measured angle (log-compressed) | Always |
| Wrist velocity / object velocity | 6 / 6 | One-tick difference of the wrist pose / – | Wrist only, object is 0 |
| Gravity direction | 3 | Wrist pose | Always |
| Target vector for lifting | 3 | Object start position + 0.1 m | Only during approach |
| Stage indicator | 4 | Sequencer state | Always (in P4 it is "approach") |
| History | 207 | Joint angles, torque proxy and previous action of the last 3 ticks | Always |
| Shape feature (BPS) | 1024 | Distances between the partial point cloud at the start and 1024 basis points around the hand center, `exp(−25·d)` | Only during approach |

- In simulation, the nearest-point vector during approach is computed on the **whole surface** of the object, including the back side the camera did not see (G-code). On the real hand the full shape is not known. For now, a shape completion (symmetry, primitive fitting) is added to the partial point cloud; at retraining this term is changed to use the partial point cloud (`pipeline.md` section 2.3) [design].
- The policy is a pure feed-forward function. Stage decisions, history, the previous command and the fixed point cloud are all state outside the policy, and our code has to hold them (G-code). The repository has no inference code for the real hand.

### C.3 Regulator tick (500 Hz)

```
every regulator tick (dt = 2 ms):
    fb = hal.read()                                  # q, dq, effort, tactile?, imu
    ps = latest PhaseState                           # phase, class, scale, gamma_ff, mode[i], role[i], release[i]
    g  = ps.scale * ps.gamma_ff
    apply_authority_policy(ps)                       # sets held[i]; on its rising edge q_held[i] = q_d_prev[i]
    for finger i in thumb..pinky:
        tau_app = dot(u[i], K[i] * (q_d_prev[i] - q[i]))             # closing torque being applied
        tau_on  = max(2 * c[i], 0.5 * target_torque(i)) if settled[i] else 2 * c[i]
        blocked = (tau_app > tau_on and dot(u[i], dq[i]) < v_eps and not at_joint_limit(i)) held for T_rise
        q_goal  = q_held[i] if held[i] else q_h[i]                   # what the commander asks of this finger
        switch state[i]:
          MONITOR:
            q_cmd = rate_limit(q_goal)
            if graded channel and not blocked:  s_bar[i] += alpha * (s[i] - s_bar[i])
            onset = (s[i] - s_bar[i] > delta[i]) if graded channel else blocked
            if onset:
                t_o[i], s_o[i] = now, s[i];  emit CONTACT_ONSET(i);  state[i] = DETECT
          DETECT:
            q_cmd = rate_limit(q_goal)
            if graded channel:
                noise     = s[i] - s_bar[i] < delta[i] / 2
                confirmed = s[i] - s_o[i] > s_c and now - t_o[i] >= T_min
                late_ok   = now - t_o[i] >= T_w and s[i] - s_bar[i] > delta[i] and (tactile channel or blocked)
            else:
                noise     = not blocked
                confirmed = blocked and now - t_o[i] >= T_min
                late_ok   = false
            if noise:                                      state[i] = MONITOR
            elif confirmed or late_ok:
                cls[i]   = ps.force_class or (GENTLE if closing_speed_of(q_h[i], last 0.3 s) < 1 rad/s else FIRM)
                D[i]     = clamp(dot(u[i], q_d_prev[i] - q[i]), 0, D_cap(i))    # hold state starts from
                q_c[i]   = q_d_prev[i] - D[i] * u[i]                             # what is being sent now
                Dn[i]    = D[i] / g
                kind[i]  = classify_contact(i);  lost[i] = false;  settled[i] = false
                emit CONTACT_CONFIRMED(i);  state[i] = REGULATE
            elif now - t_o[i] >= T_w:
                if graded channel: s_bar[i] = s[i]         # re-seed: a lasting model error is not a contact
                state[i] = MONITOR
          REGULATE:
            if links_interpenetrate_in_model(i): kind[i] = SELF       # the only downgrade while holding
            present = blocked or (fingertip taxonomy and tactile[i] > F_off)
            holding_mode = (ps.mode[i] == HOLD_FORCE and ps.role[i] != PASSIVE)
            if not holding_mode:                           # LIMIT, or a PASSIVE finger
                q_cmd  = q_goal                            # commander drives; only the force cap acts
                D[i]   = clamp(dot(u[i], q_d_prev[i] - q[i]), 0, D_cap(i))      # keep the hand-over
                q_c[i] = q_d_prev[i] - D[i] * u[i]                               # state current: bumpless
                Dn[i]  = D[i] / g;  settled[i] = false
            elif ps.role[i] == FORCE:
                target = g * y_ref(i, cls[i])
                e = target - y(i)                          # y: tactile force, tau_app, or signal increment
                frozen = (settled[i] and lost[i]) or ((cap_active[i] or D[i] >= D_cap(i)) and e > 0)
                if abs(e) > e_db and not frozen:           # anti-windup; no chasing after a lost object
                    Dn[i] = max(0, Dn[i] + (dD_max / g) * sat(e / target, 1) * dt)
                D[i]  = min(Dn[i] * g, D_cap(i))
                q_cmd = q_c[i] + D[i] * u[i]
                at_setpoint[i] = (abs(e) <= e_db and abs(dot(u[i], dq[i])) < v_eps) held for T_settle
                at_limit[i]    = ((cap_active[i] and e > 0) or D[i] >= D_cap(i)) held for T_settle
                if at_setpoint[i]: settled[i] = true
            else:                                          # ANCHOR
                F_sum = sum over FORCE fingers f that are in REGULATE and not lost of  applied_force(f)
                D_ff  = F_sum * lever[i] / K_anchor[i]
                D[i]  = move_toward(D[i], min(D_ff, D_cap(i)), dD_max * dt)
                q_cmd = q_c[i] + D[i] * u[i]
                at_setpoint[i] = abs(dot(u[i], dq[i])) < v_eps held for T_settle
                at_limit[i]    = cap_active[i] held for T_settle      # the fingers ask more than the thumb can hold
                if at_setpoint[i]: settled[i] = true
            if not lost[i] and (not present held for T_lost) and (settled[i] or not holding_mode):
                lost[i] = true;  emit LOST(i)
            if lost[i] and present:                            lost[i] = false; emit LOST_CLEARED(i)
            if contact_moved(i):                               emit CONTACT_SHIFT(i)   (once per occurrence)
            if ps.release[i]:                                  t_r[i] = now; D_r[i] = D[i]; state[i] = RETURN
          RETURN:
            if now - t_r[i] < T_unload:
                D[i]  = D_r[i] * (1 - (now - t_r[i]) / T_unload);  q_cmd = q_c[i] + D[i] * u[i]
            else:
                q_cmd = ramp_from_last_q_d_toward(q_h[i], v_open)     # q_h is the script's q_open
            opened  = norm(q_h[i] - q[i]) < eps
            stopped = (opening speed < v_eps and tau_app <= 0) held for 0.3 s
            if not blocked and (opened or stopped):
                emit RELEASED(i);  state[i] = MONITOR      # re-armed
        if ps.role[i] == ANCHOR and state[i] == REGULATE and ps.mode[i] == HOLD_FORCE:
            cap = Delta_max(70 % of the joint torque caps)             # only while it is holding as the anchor
        elif state[i] in (REGULATE, RETURN):         cap = Delta_max(class cls[i])
        else:                                        cap = Delta_max(class ps.force_class)
        q_d[i] = force_cap(q_cmd, q[i], u[i], cap)         # B.3, always on, never limits opening
        cap_active[i] = (force_cap changed q_cmd)
    supervisor.check(fb, ps, age of the commander in authority)
    hal.write(q_d, dq_d, tau_ff = 0)                 # dq_d = ramp speed on scripted ramps, else 0
    publish FingerState[i] = (state, mode, role, kind, lost, at_setpoint, at_limit, D, y, target)

names used above:
    c[i]                 joint friction torque along u (calibration C2)
    target_torque(i)     FORCE: g * tau_ref(i);   ANCHOR: D_ff * K_anchor[i]
    tau_ref(i)           class force target of finger i * lever[i]            [N m]
    lever[i]             torque along u produced by 1 N at the reference contact point (B.2)   [N m per N]
    y_ref(i, cls)        target in the unit of y: force target [N] for tactile, tau_ref(i) for applied torque,
                         m * (delta + s_c) for a signal increment
    applied_force(f)     min(target, y) of finger f, in newtons: y itself for tactile, y / lever[f] for applied torque
    K_anchor[i]          effective stiffness of the anchor finger along u
    D_cap(i)             FORCE, PASSIVE: 1.5 * g * tau_ref(i) / K(i) + d_def(cls[i]);   ANCHOR: its Delta_max
    d_def(cls)           allowed extra closing by object deformation: 0.10 / 0.25 / 0.50 rad (B.4)
    F_off                tactile force below which the fingertip counts as not touching (calibration C3)
    settled[i]           true once the finger has reached at_setpoint since the hand-over
    classify_contact(i)  SELF    if the closing travel is more than 0.6 rad past the taxonomy reference
                         OBJECT  else if the blocked link lies inside the object point-cloud hull inflated by 3 cm
                         SELF    else if the model distance from the link to the palm or another finger is under 5 mm
                         UNKNOWN otherwise.   Decided while the point cloud is valid (approach) and then kept.
    contact_moved(i)     fingertip taxonomy and tactile[i] < F_off while blocked, or the direction of the
                         external-torque vector of finger i turned by more than 30 deg since confirmation
```
This is based on Algorithm 1 of (S), extended with force cap, mode, role, contact kind and the state summary so that it works with any kind of commander. "held for T" means that the condition stays true for T without a break. Lines that use `s[i]` apply only when a graded channel (tactile, torque estimate) exists.

### C.4 Sequencer tick (25 Hz)

```
definitions (from FingerState fs and events ev):
    in_regulate(i)  := fs[i].state == REGULATE
    confirmed(i)    := in_regulate(i) and not fs[i].lost and fs[i].kind == OBJECT and role[i] != PASSIVE
    grasp_ok        := every finger of the required set (A.3) is confirmed
    near_for(d, n)  := hand centre closer than d to the object surface for n consecutive ticks
    lifted          := set when the P5 test lift starts; cleared on SUPPORT_CONTACT or when release completes
    maybe_holding   := lifted or any in_regulate(i)            # LOST does not count as "empty"
    empty_confirmed := the arm's load estimate AND vision both say the hand is empty   (both are required)
    hot             := highest joint MCU temperature >= 80 C   # read as a level, not as an event
    n_rungs(class)  := 2 for GENTLE and FIRM, 3 for POWER

on sequencer tick:
    if ev.has(FAULT or ESTOP or ARM_FAULT):                    enter ESTOP          # from any state
    if phase in P0..P10:                                       # guards are not re-applied inside RECOVER / SAFE
        if ev.new(CMD_DEAD):                                   enter SAFE(reason = command)
        if ev.new(THERMAL_URGENT) and maybe_holding:           enter SAFE(reason = thermal)
        if phase timer expired:                                enter RECOVER if phase in P4..P7 else SAFE(reason = timeout)
        if ev.new(THERMAL_WARN) and phase == P7:               change the destination to the nearest known support
        if ev.new(CONTACT_CONFIRMED) and phase in (P3, P10):   stop arm, enter SAFE(reason = contact)
    switch phase:
      P3_REACH:    authority: wrist = script, fingers = script(pre-shape)
                   if arm at pre-grasp pose:
                       if hot:                                  enter SAFE(reason = thermal)      # do not start a grasp
                       else:                                    set stiffness and limits (B.10), enter P4
      P4_GRASP:    authority: wrist = policy, fingers = policy;  mode = LIMIT
                   if near_for(0.06 m, 5) and grasp_ok for 0.2 s:            enter P5 (rung = 1, scale = 1)
      P5_SECURE:   authority: wrist = script, fingers = script(hold);  mode = HOLD_FORCE
                   on entry: raise the anchor finger's firmware effort limit (B.10); phase timer = n_rungs * 3.5 s
                   sub-states, each entered once per rung:
                   P5a settle : until every FORCE finger is at_setpoint or at_limit, at most 1.5 s      -> P5b
                   P5b lift   : lifted = true; raise the wrist 10 mm at 0.02 m/s                         -> P5c
                   P5c watch  : 0.3 s
                                pass := grasp_ok held since P5b began and no CONTACT_SHIFT
                                        and (no arm load estimate, or load rise >= w_min)
                                if pass and not hot:                                         enter P6
                                else:                                                        -> P5d
                   P5d lower  : lower the wrist 10 mm; lifted = false
                                if hot:                                            enter SAFE(reason = thermal)   # do not lift
                                elif rung < n_rungs(class) and no finger at_limit:
                                    scale = min(1.5 * scale, cap ratio of the class), rung += 1          -> P5a
                                else:                                              enter RECOVER
      P6_LIFT:     wrist target += 4 mm (+z) per tick, lead over measured <= 0.04 m, rotation frozen
                   if elapsed > 15 ticks and not grasp_ok:                   enter RECOVER
                   if ev.new(CONTACT_SHIFT):                                 enter RECOVER
                   if wrist_rise >= 0.10 m:                                  freeze wrist target, enter P7
      P7_CARRY:    follow the acceleration-limited trajectory; publish gamma_ff from the plan
                   if not grasp_ok or ev.new(CONTACT_SHIFT):                 decelerate, enter RECOVER
                   if arm at pre-place pose:                                 enter P8
      P8_PLACE:    guarded descent
                   if ev.new(SUPPORT_CONTACT):                               lifted = false; stop, wait 0.2 s, enter P9
                   if 5 mm below the computed height without SUPPORT_CONTACT: stop, enter SAFE(reason = no support)
      P9_RELEASE:  authority: wrist = hold, fingers = script(q_open);  release[i] = true for fingers in REGULATE
                   if every finger is in MONITOR:                            set low stiffness and limits, enter P10
      P10_RETREAT: authority: wrist = script, fingers = script(q_open)
                   if retreat done and object seen in place:                 enter P0

      RECOVER:     entered once; sub-states, each with its own timer
                   R0 decide  : if any in_regulate(i):                       # fingers are gripping: never just back off
                                    if lifted and not empty_confirmed:       -> R1
                                    else:                                    -> R2      # on its support, or proven empty
                                elif lifted and not empty_confirmed:         -> R1
                                else:                                        -> R3
                   R1 set down: go at reduced acceleration to above the nearest known support (the pick spot is always one),
                                then guarded descent as in P8
                                SUPPORT_CONTACT: lifted = false              -> R2
                                no contact 5 mm below the computed height, or timer (trajectory + 5 s):  enter SAFE(reason = no support)
                   R2 release : as P9 (script q_open, release[i] = true, RETURN); every finger in MONITOR  -> R3
                                timer 6 s:                                   enter SAFE(reason = release failed)
                   R3 back off: only with every finger in MONITOR. Script q_open, wrist retreats to the pre-grasp pose;
                                timer trajectory + 2 s
                                then: retry left  -> enter P1 (same plan)
                                      re-plan left -> enter P1, then P2 with the next candidate
                                      else         -> enter SAFE(reason = exhausted)

      SAFE:        entered once; never re-entered from itself
                   S0 stop    : decelerate the arm to a stop
                                if any in_regulate(i) or lifted:
                                    if lifted and not empty_confirmed:
                                        if reason == no support:             -> S3      # set-down already failed once
                                        else:                                -> S1
                                    else:                                    -> S2      # on its support, or proven empty
                                else:                                        -> S4
                   S1 set down: as R1 (for reason = thermal: the nearest known support)
                                SUPPORT_CONTACT: lifted = false              -> S2
                                no contact, or timer:                        -> S3
                   S2 release : as P9 (release[i] = true); done, or timer 6 s -> S4
                   S3 hold    : keep the grip (HOLD_FORCE), wrist holds, call the operator; at most T_hold_max,
                                sooner on THERMAL_URGENT; then lower the wrist, grip kept, to 20 mm above the
                                computed support height                      -> S4
                   S4 stopped : fingers keep their current targets, wrist holds; wait for the operator -> P0   (terminal)

      ESTOP:       hand and arm emergency stop; wait for the operator (clear cause, clear fault, re-enable) -> P0

    publish PhaseState(phase, wrist authority, finger authority, mode[i], role[i], class, scale, gamma_ff, release[i])
```
- `ev.new(X)` means the event arrived newly on this tick. It does not fire again on every tick while the condition lasts.
- `enter` means to change the state and perform the start action of that state once.
- Conditions are decided from `FingerState` (the state summary), not from notifications. Notifications are used for the log and for immediate reactions (for example, unexpected contact).
- After stopping with the object held in S3, the last safeguard is the firmware's thermal protection. To avoid reaching that situation, the carry path is kept close to a known support [design].

### C.5 Wrist command handling

| Segment | Rule | Basis |
|---|---|---|
| P4 (policy) | Target = measured pose + increment. Re-anchored to the measured pose every tick | (G-code) |
| P6 (lift) | Target += 4 mm (+z). The target is integrated but does not lead the measured pose by more than 4 cm. Rotation frozen | (G-code) |
| End of P6 – start of P7 | The target is frozen. Not re-anchored to the measured pose | (G-code) |
| P7, P8, P10 | Follow the planned trajectory | [design] |

Why "freezing" matters: if the target is kept tied to the measured pose during the hold segment, a small sag by the load accumulates. The GRIT code has the same problem and fixes the target in the hold segment (G-code).

### C.6 Supervision flow

```
supervisor.check:
    joint position / velocity outside soft limits        -> clamp, log LIMIT
    effort above the firmware-side limit for > 20 ms     -> on that joint, allow no further move in the closing
                                                            direction this tick; opening and unloading stay free; log LIMIT
    mcu_temp > 80 C, or predicted to reach 85 C in time  -> THERMAL_WARN      (once, on the rising edge)
    mcu_temp > 85 C                                      -> THERMAL_URGENT    (once, on the rising edge)
    firmware stalled-joint warning                       -> log only
    command of the commander IN AUTHORITY older than 80 ms   -> freeze its targets, log CMD_STALE
    ... older than 300 ms, or PhaseState older than 300 ms   -> CMD_DEAD      (once)
    comm response rate low / frames lost                 -> log COMM_DEGRADED
    device fault code != 0, communication lost           -> FAULT(code)
```
- When a force exceeds a limit, all the supervisor does is "no further closing". It does not block opening or unloading. Freezing the whole target could stall the release.
- Reaching the force cap (`LIMIT`) is part of normal operation. It alone does not lead to SAFE.
- Dropout monitoring looks only at the commands of the commander that holds authority in that stage. In stages where the regulator handles the fingers, the script still sends the wrist target and the finger hold target at 25 Hz.
- The hand itself also has overcurrent, overtemperature and communication-loss protection (W). The supervisory layer is there to react earlier and more gently than that. (F) also keeps a separate safety monitor outside the policy that watches communication, electrical limits and posture.

### C.7 Conditions that connect simulation and the real hand

For the policy to produce the same force on the real hand as in training, the "action → joint torque" relation must be the same.

```
torque of a blocked finger = min( K · 0.2 · |a| ,  τ_cap )
```

| | GRIT simulation (G-code) | Manufacturer model (W-model) | Real hand |
|---|---|---|---|
| Stiffness `K` | 20 N·m/rad (all joints) | 0.18–0.69 N·m/rad | Not measured |
| Torque cap `τ_cap` | Actuator limit overridden to 2.0 N·m on all joints | Finger MCP flexion 2.0, thumb CMC 0.6, thumb MCP·IP and PIP·DIP 0.3, abduction 0.2 | Not measured |

- GRIT's kp 20 was chosen to match step responses with other hands, and the original provider also wrote that the actuation gains await system identification (SOURCE.md in the G-code). It differs from the manufacturer-model values by a factor of about 30–110.
- The GRIT setup overrides the limits of all twenty actuators to 2.0 N·m with `forcerange: 2.0` in the hand configuration file. In the manufacturer model, sixteen of the twenty are 0.2–0.6 N·m (G-code, W-model). The model's joint side still keeps the manufacturer's limits separately, but we could not confirm whether the physics engine applied them. If it did not, the bundled Wuji teacher policy relies on torques the real hand cannot produce.
- Either way, the bundled policy is not put on the real hand as is. Stiffness and limits are measured on the real hand (`pipeline.md` section 3), the simulation is corrected with those values, and the policy is retrained (`pipeline.md` section 2). (F) went through the same procedure on a first-generation Wuji hand, and the actual joint stiffness was 15–22 times the nominal model.
- Stiffness also matters for the anchor finger. With low stiffness the thumb is pushed back far when it takes load. The feed-forward in B.6 reduces this, but the stable stiffness range on the real hand has to be confirmed in calibration (C5).

---

## D. Assumptions this design relies on

| # | Assumption | If wrong | How to check |
|---|---|---|---|
| 1 | On our hand (Wuji Hand 2.2 format), contact onset can be caught within 0.2 s by stall detection or external-torque estimation | Tactile module is required | Calibration C2, C3 |
| 2 | The commanded torque (stiffness × offset) matches the actual fingertip force to about ±0.2 N | Operate force targets by tactile only, or separate the classes only by torque cap | Calibration C3, C5 |
| 3 | The force target of a class is sufficiently larger than joint friction | That class cannot be used without tactile | Calibration C2 |
| 4 | Using the policy only for "approach and grasp" is enough for the grasp to be established | Use the option in A.6 | Simulation A/B |
| 5 | Tying the posture after the grasp is established and regulating only force keeps the object during carry | Retrain including the carry segment | Simulation + real hand |
| 6 | The arm response can be matched to the simulated wrist response | Randomize the wrist response and retrain | Measure the realization rate in simulation |
| 7 | The approach observation can be built from a partial point cloud + shape completion | Retrain the student observation on the partial point cloud | Swap the observation in simulation and test |
| 8 | The hand state stream arrives at 500 Hz or faster | Lower the regulation rate and re-set thresholds and windows | Measure |
| 9 | The arm has a force estimate that can tell support contact and load | First verify a way to detect the support from hand-side signals. Block the empty-hand pass by video | Check the arm specification, bench test |
| 10 | The learned policy can still grasp under the per-class force caps | Until the caps are put into training, use GENTLE only by script or teleoperation | Evaluate in simulation with the caps varied |
| 11 | Self-contact can be told apart with the hand model | An empty hand is mistaken for a grasp. Rely on load check or video check | Simulation, bench test |

The test procedures are in the calibration and evaluation sections of `pipeline.md`.

## E. Review history and open problems

This section is a record of the document stage, before implementation. Up to that point the control logic had never been run, and it went through three independent reviews (a reviewer who did not write the document went through it, including the pseudo-code). The results of implementing it in MuJoCo and running it, and what was fixed there, are in section F. The text and pseudo-code of A–C are left as they were at the document stage. Where they differ from the code is described in F.2.

| Version | Review result | Applied in |
|---|---|---|
| First | 6 defects to fix before implementation, 17 additions, 2 minor items | Second version |
| Second | Of 25 first-review findings, 15 resolved, 9 partly resolved, 1 (thumb) fixed but wrong. 2 new defects, 7 additions, 6 minor items | Third version (this document) |
| Third | Of 15 second-review findings, 9 resolved, 6 partly resolved. 1 new defect, 5 additions. The reviewer's judgment: once these are fixed, a simulation skeleton can be built | Revised third version (this document) |
| Revised third | Not reviewed again as a document. The implemented code was reviewed (F.5) | Section F |

**Defects fixed from the first version**

| Defect | First version | What was fixed |
|---|---|---|
| Force drops at the hand-over | Force hold started with offset 0 from the posture at the moment of contact confirmation | Take over the target that was being sent just before (B.6) |
| Sign of the closing direction | Limited only the positive direction | Limit by the per-joint closing sign; side joints in both directions (B.3) |
| Transition that never happens | Nothing signals that a target was reached. Waited for notifications from fingers that never touched | Defined the state summary and fixed the P9 condition (B.5, B.9) |
| Re-grasp after release | A released finger followed the old policy target | The commander always sends the targets of all fingers; in P9 the open posture (B.5, C.2) |
| Opening the hand in the air | RECOVER opened the hand while holding | If the hand may hold an object, set it down first (A.4, C.4) |
| Force jumps on stiffness change | Stiffness raised in carry and lowered before put-down | Stiffness fixed while holding (B.10) |

**Defects fixed from the second version**

| Defect | Second version | What was fixed |
|---|---|---|
| Thumb pushed back | The thumb in the support role was given the force-class cap of one finger. The thumb must take the sum of the fingers | Thumb cap is 70 % of the joint cap, a feed-forward offset matched to the sum, and the sum must not exceed the thumb limit (B.6) |
| Hand can still open in the air | "Holding" trusted the lost notification. If the signal went wrong and every finger reported a loss, it was taken as an empty hand and the hand was opened | Treated as holding if the object was lifted or any finger is in REGULATE (C.4) |

Additions in the second version: tied the stall-detection threshold to friction and the hold target, added a persistence condition to contact onset, separated self-contact and empty hand from object contact, applied supervision conditions only when an event newly arrives and not again inside RECOVER and SAFE, kept the supervisor from blocking opening, wrote RECOVER and SAFE as procedures with an end, did not confirm model error as contact, end condition of release, number of ladder rungs, made the feed-forward reversible, undefined names.

**Fixed in the third version**

| Problem | Third version | What was fixed |
|---|---|---|
| Backing off while holding (defect) | When recovery found "confirmed empty", it retreated without releasing the fingers. If that check is wrong, the next attempt opens the hand in the air | If any finger is gripping, the release procedure is always taken. The empty-hand judgment holds only when both load and video say so (C.4) |
| Thumb pushes hard during approach | The support cap (70 % of the joint) also applied during approach | Applied only after entering force hold (B.6, B.10, C.3) |
| False loss right after hand-over, then stop | The stall threshold jumped to half the target at the hand-over, so the finger was judged lost, and that judgment blocked the integrator that raises force | Raise the threshold and judge loss only after the target has been reached once (B.5, C.3) |
| Thin-object pinch misjudged as self-contact | The 5 mm inter-link check ran before the object check | Object-region check first. Not changed while holding (B.5) |
| Overheating warning missed | The warning arrives once, and is discarded if it arrives before the grasp | Check the temperature value before grasping and before lifting (B.11, C.4) |
| Thumb feed-forward counted the lost fingers' share | The sum included lost fingers and fingers at the cap | Sum only the force that fingers that are not lost actually produce (B.6) |

Besides: ladder times and number of rungs, definitions of the names used in the pseudo-code, closing limit computed to match the stiffness.

**Known open problems**
- The revised third version has not been reviewed. In all three reviews, new problems came out of the fixed version (defects to fix before implementation went 6 → 2 → 1). Assume that some remain in this revision too.
- Support contact detection and the empty-hand check rely on the arm's force estimate. The arm is not decided (D, item 9).
- The change of the torque coefficient with temperature during long holds is not compensated (B.11).
- The rule for choosing the class by closing speed in teleoperation only draws a boundary between the experimental ranges of (S); it is not a value tested in this structure (B.4).
- The contact kind decision (self-contact, object region) depends on the accuracy of the hand model and the partial point cloud (D, item 11).

Running these in a simulation skeleton (`pipeline.md` M1) is faster than refining these problems further on paper. The pseudo-code is the starting point of that implementation, not a finished specification.

---

## F. What came out of the implementation (M1) and the extra-task tests

On 2026-12-01 and 12-02, this design was turned into code in `../handctl/` and run in MuJoCo (the manufacturer's left-hand 2.2 model, one hand, no arm). It is the M1 scope, with scripted closing only and no learned policy. How to run it and the code structure are in `../README.md`.

### F.1 Results

- **Tests**: 193 pass. Regulator 24 (pure-Python finger model), sequencer 99 (fake inputs), commander and trajectory 13, planner 20, grasp posture 8, MuJoCo whole 10, evaluation tools 9, in-hand manipulation 10.
- **Correction (night of 2026-12-02)**: The figures first written here (normal 60 / 60, rough conditions 57 / 60, completion by force class 18 / 18 · 60 / 60 · 18 / 18) were obtained with the **friction between hand and object always at 1.0**. MuJoCo uses the larger of the friction coefficients of the two touching geoms, and the fingertip was 1.0, so the "friction 0.6–1.0" given per trial did not apply to hand-object contacts. The values below were measured again after fixing friction so that it actually applies, making the success criteria strict (a drop is a failure; the weight given to the regulator is fixed), and including all the changes that came out of the extra-task tests (`extra-tasks.md`).
- **Pick-and-place success rate** (force class FIRM; per trial randomized object position ±15 mm · box orientation ±0.4 rad · mass ±20 % · fingertip-object friction 0.6–1.0)

| Condition | Box 45 mm | Cylinder diameter 45 mm | Ball 55 mm | Total | Value first written |
|---|---|---|---|---|---|
| Normal | 20 / 20 | 17 / 20 | 20 / 20 | 57 / 60 (95 %) | 60 / 60 |
| Rough conditions | 20 / 20 | 19 / 20 | 16 / 20 | 55 / 60 (92 %) | 57 / 60 |

  "Rough conditions" deliberately make the values known to the regulator wrong and add noise: stiffness +25 %, joint friction −30 %, gravity model 85 %, encoder noise 0.5 mrad, arm force-estimate noise 0.08 N, object position error 3 mm, and, added this time, object size error 5 %, table height error 2 mm, and 30 % of the visual queries unanswered during the grasp.
  Failures in the normal condition: lost while lifting or carrying 2, timeout 1. Failures in rough conditions: lost while lifting or carrying 3, object did not follow in the test lift 1, left its place after the release 1. Of the 8 failures in the two conditions, 7 had friction of 0.76 or lower. "Lost" means the object fell while being lifted or carried after passing the test lift. The hand noticed and stopped, but the object had already fallen.
  The M1 end condition (at least 90 % over 3 object types × 20 runs) is met in both conditions. Among those counted as successes, 4 of the 57 in the normal condition and 2 of the 55 in rough conditions dropped the object once while lifting or carrying and then picked it up again to finish (counted as success because the shapes are rigid).

- **Contact force by force class** (normal condition. 6 runs per class per object; FIRM is the 60 runs above)

| Class | Force target per finger | Actual contact force per finger during carry [N] mean (range) | Thumb [N] | Maximum during closing [N] | Completed |
|---|---|---|---|---|---|
| GENTLE | 0.5 N | 0.45 (0.41–0.49) | 1.15 | 1.01 (max 1.27) | 18 / 18 |
| FIRM | 1.0 N | 0.73 (0.44–0.92) | 1.80 | 1.27 (max 1.83) | 57 / 60 |
| POWER | Friction-based, 1.0 N or more (2.5 times heavier object) | 0.88 (0.73–1.32) | 1.97 | 1.32 (max 1.86) | 15 / 18 |

  The contact force is the actual value computed by the simulator (the regulator cannot see it). In rough conditions it was 0.47 N for GENTLE and 0.80 N for FIRM, and the 2.5 times heavier object (POWER) completed 15 / 18 runs. Failures of POWER: lost while lifting or carrying 1, lost while carrying (weight disappeared) 1, object did not follow in the test lift 1 (normal); lost while lifting or carrying 2, object did not follow in the test lift 1 (rough conditions). The actual force is smaller than the target because what the regulator matches is the "closing-direction torque", and the lever that converts it to force is an approximation that assumes a pad-center contact (the "force target is an approximation" in B.4).

- **Fault scenarios**: 11 of 11 ended as designed.

| Situation | What happened | Final state | Verdict |
|---|---|---|---|
| Normal run | Completed to the end | DONE | As designed |
| Object moved out of reach just before the grasp | Closed on an empty hand → grasp not established → one recovery → no object within reach, so stop | SAFE/S4 (no plan) | As designed |
| Object moved to another spot on the table just before the grasp | First attempt failed → perceived again → picked it up at the new spot and completed | DONE | As designed |
| 0.8 kg box (a weight this grasp cannot lift) | Raised force to match the measured weight → set it down when it was lost during the lift → stopped without carrying | SAFE/S4 (no plan) | As designed |
| Object slips out of the hand during carry | Noticed the loss → released and backed off → perceived again, picked up and completed | DONE | As designed |
| Joint temperature 86 °C during carry | Set it down on the nearest support → released → stopped | SAFE/S4 (thermal) | As designed |
| Joint temperature 81 °C before the grasp | Did not grasp, stopped | SAFE/S4 (thermal) | As designed |
| Approach-and-grasp commander stops sending commands | Targets frozen after 80 ms, SAFE after 300 ms | SAFE/S4 (command) | As designed |
| Place spot outside the table (no support) | Support not detected → did not release in the air, stopped holding and called a person | SAFE/S4 (no support) | As designed |
| Device fault during carry | ESTOP (motors off and the object falls. A limit the design accepts) | ESTOP | As designed |
| Image capture fails repeatedly | Did not move, stopped | SAFE/S4 (perception) | As designed |


### F.2 Design changes made after running it

These are things that showed up in simulation after implementing the pseudo-code (C.3, C.4) and were fixed. The markers on the code side (F-1 … F-9) are the same as in the header of `../handctl/regulation/regulator.py`.

| # | Design | What happened when run | What was fixed | Related section |
|---|---|---|---|---|
| F-6 | Closing direction `u` = joint direction toward the reference posture `(q_ref − q_open)` | For a finger whose segments turn in opposite directions (the thumb), the "velocity along `u`" does not become 0 even when the pad is blocked by the object. The thumb was pressing the object with 2 N but contact was not confirmed, so the grasp was not established | `u` = the direction in which the pad presses the object, carried into joint space (`J_pad^T · n`, normalized). Then `u·dq` is the speed of the pad toward the object, and `u·K(q_d − q)` is the generalized force in that direction. For taxonomies without pad information the original rule is used | B.2, B.5 |
| F-1 | `tau_ff = 0` | With the manufacturer stiffness (0.18–0.69 N·m/rad), the finger's own weight alone puts on a torque of 20–40 % of the GENTLE target. A gravity share is mixed into the "closing torque being applied" | The gravity torque computed with the hand model is sent as `tau_ff` | B.5, C.3 |
| F-2 | Class cap = "joint torque equal to twice the target" | Converted with the per-joint lever, the cap of a side joint becomes 0, so that joint cannot follow the command at all; it also disagrees with the force-hold offset (along `u`) and hits the cap at the second rung of the ladder | Define the cap along `u`: offset cap of joint j = multiplier × `|u_j|` × target offset. Minimum torque cap of 0.03 N·m on all joints | B.3, B.4 |
| F-7 | Whether in contact while holding = stall detection (including the velocity condition) | When the finger velocity spikes for a moment from the wrist acceleration at the start of carry, stall detection switches off for 0.1 s at a time, and after a few overlaps a loss is reported. It went to recovery while holding the object fine | While holding, only "the closing torque stays above the threshold" is checked. Clearing a loss still requires the full stall detection | B.5 |
| F-5 | Stall threshold = half the target torque (after reaching the target) | After a loss the offset is frozen, so the torque cannot rise again to half the target. A loss could never be cleared | While lost, the threshold goes back to twice the friction. When cleared, the check against the reference posture is made again, and the target has to be reached again before the next loss is judged | B.5 |
| F-8 | `at_limit`, integrator stop = "cap is active" | The force loop stopped just because a side joint was held by a small cap | Count only when the closing joint was clipped on the closing side | B.6 |
| F-9 | Force loop speed = `Ḋ_max · sat(e / target)` | The error shrinks with time constant `target offset / Ḋ_max` (1.7 s at the manufacturer stiffness), so no finger reported reaching its target within the 1.5 s of P5a | Added a gain: `Ḋ_max · sat(3·e / target)` | B.6 |
| F-3 | The hand-over value is the one computed every tick in LIMIT mode | It is a tick old, so a small step appears when the target is moving | Re-take it from the target sent just before, on the tick when the mode changes | B.6 |
| F-4 | When `scale` or `γ_ff` changes, `D` follows by the same ratio and returns exactly | On the tick of the change the feedback value (commanded torque) is still at the old scale, so the integration on that tick takes one step in the opposite direction | Skip the integration on the tick when the scale changes | B.6, B.8 |
| – | `CONTACT_SHIFT`: if the joint-torque ratio turns by more than 30° | The load applied during lifting alone exceeded 30° (the contact had not moved) | Raised to 60°. On a hand without tactile sensing the basis for this criterion is weak. A way to estimate the contact position directly is needed | B.5 |
| – | If lifting or carrying fails with a loss, RECOVER then retry with the same plan | When the test lift passed but the object was lost during the lift, trying again with the same force repeated the same failure three times | After recovery from a loss in P6·P7, the next attempt starts one rung higher on the ladder (within the class limit) | A.4, B.7 |
| – | POWER force target = friction-based | For a light object the friction-based value becomes as small as joint friction (ball 60 g: 0.18 N per finger), and the object was lost during the lift | POWER is not set smaller than the FIRM value | B.4, B.7 |
| – | Release target = fully open posture | Releasing a low object with the palm down, the tips of the open fingers poke the support | Place the release posture on the grasp-posture family (a posture in which the pads are 40 mm wider apart than the object width) | B.9 |
| – | Approach direction | This hand cannot oppose the thumb with the fingers pointing down (only possible by bending the finger base joints backward). The thumb pad and the finger pads face each other along the hand's length in front of the palm | Approach with the palm facing the object. Same as the GRIT start-pose condition ("palm faces the object") | A.2 |
| – | Grasp height = object center | On a low object the thumb tip pressed the support with 3 N | Raise the grasp height so that the fingertips are 12 mm off the support (reduced to 5 mm in F.7) | A.2 |

### F.3 What was put into the simulation

- The manufacturer model has no joint friction (damping 0, friction 0). Because stall detection uses friction as its reference, joint friction of 0.003 N·m and a small damping were added. The real values must be obtained by calibration C2.
- The joint impedance law (τ = Kp·(q_d − q) + Kd·(dq_d − dq) + τ_ff, effort limit) is computed directly at 1 kHz, not with the manufacturer model's position actuators. That makes it the same as the MIT-mode formula and lets stiffness and limits be changed while running.
- There is no arm. A Cartesian impedance servo (4000 N/m, force cap 60 N) is applied to the wrist, with the hand weight and the planned acceleration fed forward. The servo's feedback force passed through a low-pass filter is the "arm's force estimate". The load check of the test lift and the support-contact detection use it.
- Rolling resistance was added to the objects. Without it, a ball rolls on forever from a small push at the moment of release.
- For grasp postures we did not use GRIT's table of 30 taxonomies; we made two new ones (`../configs/grasps_left.yaml`, figures in `figures/grasps/`). Postures in which the thumb and finger pads face each other were solved by inverse kinematics, and overlap with the object, self-collision, and the path from the open hand to the posture were checked statically.
  - `tripod` (thumb + index·middle, flat faces): passed all checks. The gap between pads can be narrowed from 88 mm to 3 mm.
  - `quad` (thumb + index·middle·ring, round objects): passed the required items, and three items fall slightly short of the criterion (cannot be narrowed below 30 mm, the thumb pad deviates 31.5° from the opposing axis, the center moves 4.9 mm when closed far). It was used without problems for cylinders and balls of diameter 45–55 mm. It is not used for boxes.
  - In both postures the thumb-base abduction joint is near its limit (margin 0.06 rad). If the zero point of that joint is off even slightly, the opening width shrinks first.
  - The distance from the palm to the grasp center is 76–80 mm. Objects that reach deeper than that cannot be wrapped in this posture.

### F.4 Findings from implementing the sequencer

These were written down by the implementer while turning the pseudo-code into code. Some were left unfixed.

| Finding | Handling |
|---|---|
| At the end of P6, "switch to HOLD and enter P7" requires a MOVE to go out on the first tick of P7, so HOLD is never seen | HOLD and MOVE are sent one after the other on the same tick. The commander only sees MOVE (the target continues from where it was) |
| When entering RECOVER while the wrist is moving, it must be stopped first (not only in P7 but also in P4, P5 and P6) | If moving, send STOP, and start R1–R3 after it has stopped |
| If the P5 time limit expires during the test lift (P5b, P5d), RECOVER is entered with the hand lifted 10 mm | Left as is. R1 sets it down from 10 mm |
| If the release in R2 does not finish within 6 s and goes to SAFE, S0 sends it back to S2 and tries the 6 s once more | Left as is |
| The empty-hand load reference is read on only one tick, when entering P4. If the arm is accelerating or decelerating at that moment, the reference is off (on the safe side: it is taken as not empty) | Left as is. It is better to change it to an average over several ticks |
| In S3 (holding and calling a person), a confirmation by the person is not accepted. It is accepted only in S4 and ESTOP | Left as is. It is better to accept confirmation in S3 too |
| Inside RECOVER and SAFE, urgent overheating events are ignored (S3 is the exception) | As designed. Overheating during R1 and R2 is left to the firmware protection |

### F.5 Independent code review

A reviewer who had not written the code was given only the design document and the code and asked to find defects. There were no critical defects; 7 important findings and 6 minor findings came out. The reviewer ran the suspicious places directly to confirm.

| # | Finding | Handling |
|---|---|---|
| 1 | The loss of an object during carry is not noticed. When the object falls out, the thumb and finger pads touch each other and torque stays applied, so no loss notification arrives. In simulation, the links penetrating each other because of the physics engine's soft contact was caught as self-contact and led to recovery; the real hand has no such signal | Fixed. In P6·P7, the weight that the arm felt during the test lift disappearing for 0.2 s is taken as a loss. This is exactly the case where D, item 9, says "the load check or video check must catch it" |
| 2 | The rule that sets the force target from the weight measured in the test lift (B.7) was missing. A 0.25 kg box was lifted with FIRM (sum over fingers 2 N, 2.3 N needed) and dropped at 10 cm height | Fixed. In P5c the required force is computed from the measured weight; if it falls short, the scale is raised and the grasp settled again (P5e) before lifting. If even the class limit is not enough, set it down and re-plan. The weight is measured relative to the empty-hand reference (the increase over before the lift includes the force with which the fingers were pressing on the support) |
| 3 | A finger that never reached its target (a finger stuck at the limit) cannot report a loss even when it loses the object | Fixed. The loss judgment opens when the finger is stuck at the limit or 1.5 s after the hand-over |
| 4 | A new move always starts from rest, so the wrist velocity spikes. In P6 → P7, +0.10 → −0.08 m/s, acceleration about 7 m/s² (the limits are FIRM 2, GENTLE 1) | Fixed. If a new move arrives while moving, it first decelerates and then starts. The lift also raises speed within the acceleration limit |
| 5 | The retreat (R3) does not keep "only when all fingers are in MONITOR". A finger that was in DETECT at the moment of the P4 timeout stays in REGULATE for good if it is confirmed during the retreat | Fixed. While the script target is the "open posture", release is always requested from fingers in REGULATE, and R3 does not move the wrist until all are in MONITOR |
| 6 | When a loss is cleared, the contact kind is not looked at again (after a thin object falls out, fingertip-to-fingertip contact stays classified as object contact) | Fixed (at the clearing, self-contact is judged again from the link distances of the hand model). Not confirmed with a thin object |
| 7 | The simulation is easier than the design's assumptions. The stiffness, friction and gravity models used by the regulator come from the same model as the simulator, there is no noise, and the video check is always right | Made an option to add calibration error and noise, and ran the evaluation once more (the "rough conditions" in F.1). The video check is still ground truth |
| 8 | The wrist reach tolerance (10 mm) is the same as the test-lift height, so "reached" holds without moving | Fixed (3 mm) |
| 9 | When a person confirms in S4, the hand opens without releasing the force | Fixed (goes through the release procedure by the rule of item 5) |
| 10–12 | The deadband flag was not initialized. Tried once more with the same plan even though there was "no force margin" (A.4 and C.4 disagree). The acceleration feed-forward arrived one tick late | Fixed |
| 13 | Some tests pass even when the action their name describes is broken | Fixed those tests and added tests for the missing cases (closing direction given by the plan, object-contact classification, loss of a finger stuck at the limit) |

The reviewer's separate assessment of F-1 … F-9 was mostly "valid". There are two caveats. With the gravity feed-forward (F-1), on the real hand the model error mixes directly into the "torque being applied", and the firmware effort limit does not count the feed-forward torque (neither was fixed; all we did was make the gravity model wrong at 85 % in the rough-conditions evaluation). The relaxed threshold while lost (F-5) resolves a deadlock of the design but opens the problems of items 3 and 6 above (both were fixed).

**Design rules not implemented** (listed by the reviewer, still open)
- B.6: the check at planning time that the sum of finger forces does not exceed 1/1.2 of the thumb limit
- B.8: confirming the acceleration feed-forward with the hand IMU (the simulator has no IMU values)
- B.11: the warning that predicts reaching 85 °C from the temperature rise rate
- C.6: soft-limit monitoring, blocking closing 20 ms after the effort limit is exceeded, communication quality warning, logging of stall warnings
- B.5: the external-torque estimation channel (channel 2), the 2 s baseline measurement at start and the per-channel noise width
- A.3: "three or more links" for palm-assisted wraps, "half or more" for taxonomies without the thumb (now a fixed count set by the plan)
- B.4: the check that classes whose force target is less than twice the joint friction need tactile sensing

### F.6 What is still not confirmed

- It has never been run on a real hand. Stiffness, friction and torque caps are values from the manufacturer's simulation model, and joint friction is a value we put in.
- There is no learned policy (P4). Approach-and-grasp is a script.
- Because there is no arm, the "arm's force estimate" is the feedback force of the wrist servo. The quality of the real arm's force estimate changes the support-contact detection, weight measurement and loss judgment (item 1 of F.5).
- The video check (whether the object rose with the hand, whether it is near the hand, whether it was put in place) is an answer made by the simulator. It was changed to use position only, and in rough conditions 30 % of queries go unanswered, but we do not know how much a real camera can answer when the hand hides the object.
- The friction between the real fingertip and the object is not known. The results depend heavily on that value (F.7).
- The code fixed after the review was not reviewed again. After the fixes, the tests, scenarios and evaluation were run again (F.1).

### F.7 What came out of the extra-task tests (2026-12-02)

We tested picking up a bulb, an egg, a grape, a strawberry and a chopstick, and three kinds of in-hand manipulation. The results, tables and video locations are in `extra-tasks.md`. Here we list only **what changed in the design and the code** because of those tests.

**Flaws in the evaluation method** (why the numbers in F.1 were measured again)

- The friction given to an object was not applied to hand-object contacts (MuJoCo uses the larger one, and the fingertip was 1.0). The object's sliding friction now applies to all contacts of that object.
- The maximum contact force counted only one contact point of the fingertip, so it came out at half. Now the total force given by one segment of the hand is measured at every physics step.
- It looked only at the position after release, so dropping the object still counted as success. Now it is a failure if the object sinks by more than 3 mm after the hand starts to open (up to 6 mm if it was touching the support at that moment). An object touching the table or a support while being lifted and carried also counts as a failure.
- The mass varied per trial was also fed into the weight given to the regulator. The weight given is now fixed.
- The visual judgment read the simulator's contact force. It now uses position only.

**Changes in the design**

| Related section | Original design | What happened when run | What was fixed |
|---|---|---|---|
| A.2, F.2 | Raise the grasp height so that the fingertips are 12 mm off the support | For a low round object (an egg lying on its side), the pads pressed 7 mm above the widest point and the grasp force pushed the object down. With real friction 0.6, 0 of 6 runs | Reduced the clearance to 5 mm (6 of 6 runs). The rough-conditions evaluation, in which the table height is known with an error of 2 mm (standard deviation), was also done with this value |
| B.2 | Two grasp postures that grasp with the middle of the pad | The thumb tip sits 17 mm lower than the pad, so the pad cannot reach objects below 29 mm in height (grape, strawberry, chopstick) | Added the fingertip-pinch posture `tips` (thumb tip + index·middle tips) |
| B.2 | Contact point height = object center | The tip of a fingertip is round. Pinching at the center height touches above the widest point (or the upper edge) and pushes the object down (contact surface slope of 22–35° was measured). Chopstick on a support, 0 of 10 runs | `tips` seats the object up to 8 mm above the fingertips (as far as the table allows). If a thin object cannot be seated even 2 mm, the plan is rejected |
| B.5 | Closing target = 35 mm inside the object surface (up to the end of the posture family) | A 6 mm chopstick is almost the same as the end of the family (3.9 mm), so it stops after squeezing only 2 mm. No torque is applied and contact was not confirmed | Put the closing target at least 12 mm inside the surface. Only families that end with the fingertips meeting the thumb close past the end (`quad` does not) |
| A.3, D-9 | The test lift is judged by the weight on the arm, and a loss during carry by that weight disappearing | The weight of a 7 g grape (0.07 N) cannot be measured by the arm's force estimate. It said "lost" while the grape was held fine | If the arm does not feel the weight in the test lift (less than the larger of 0.3 N and 30 % of the given weight), ask vision "did the object rise with the hand?". For objects with a measured weight under 0.4 N, monitor during carry by asking "is the object near the hand?" every 0.2 s (two consecutive "no" answers mean it was lost). Whether it is felt is decided by the measured value, not by the given weight |
| A.3 | (first implementation of the above) pass if "the hand is not empty" | Even with the grape left on the table it passed, because the fingers were touching it (independent review C1) | Changed the question to "did it rise?". If there is no answer, wait 1 s, and if still none, do not raise the force and go to SAFE ("cannot see the object") |
| A.3 | Ask "did it rise?" once | With a visual height error of 3 mm and a threshold of 5 mm, a single answer is wrong once in twenty. At moments with no answer, an object given as heavy was immediately treated as "not grasped" (independent review, second round) | Ask three times in a row and decide by majority. Wait up to 1 s for the answer regardless of the given weight |
| A.3, D-9 | Ask every 0.2 s during carry; two consecutive "no" answers mean a loss | When the object fell near the end of the move, the carry ended before two looks, and the "put-down" was done over an object lying below. When a moment with no answer came in, the count was cleared (independent review, second round) | Before the put-down, check once more that the object is visible near the hand, and then go down. No answer does not clear the count |
| D-9 | Loss criterion = a fraction of the given weight | An object much lighter than the given weight counts as "weight disappeared" throughout the hold (independent review, second round) | If the weight measured in the test lift is smaller, use that as the criterion |
| B.8 | The acceleration limit applies to carry (P7) | Lift (P6) started with the default acceleration (2 m/s²) | The lift also follows the acceleration limit of the force class |
| B.9 | The put-down spot knows only the support height | When picking from a support and placing on the bare table, the fingertips touched the table first and the object was released 5 mm above it (independent review I1) | At planning time the fingertip clearance is checked at the put-down spot as well (rejected if it fails). The plane height around the put-down spot is received separately |
| A.4 | Re-plan = raise the candidate number by one | The candidate list was rebuilt on every look, so when there was only one grasp type the first re-plan ended with "no plan" and the real reason was not left in the log (independent review I2). In the first fix, when a retry changed the type, a type that had already failed came out again (independent review, second round) | Remember every type that has been given out (a retry uses the same type, a re-plan a type not yet tried). If the classification of the object shape changes, types that do not fit are dropped. When stopping, the earlier failure reason is left in the log |
| B.2 | A tall object is grasped near its upper edge | Applied to a round object, it grasps above the widest point | Applied only to straight walls |

**What we learned from running it**

- **The friction between fingertip and object decides the result.** With friction of 0.7 or more, everything except the grape is grasped with the gentle force; at 0.5 most round objects fall out. Even for the basic shapes, near friction 0.6 the ball and the cylinder slip slowly during the carry and fall out. The value for the real fingertip is not known.
- **Gripping harder does not help.** In a contact that presses above the widest point, the pressing force pushes the object out. For the bulb and the grape, FIRM was worse than GENTLE.
- **The grape is dropped during the carry even at friction 1.0.** With the gentle class, 9 of 10 runs went to the end, but 8 of those dropped it near the end of the carry and picked it up again. At first this drop was not noticed, and the evaluation counted it as a success (revealed by the second independent review).
- **An object is lost even after passing the test lift.** With low friction the object falls while being lifted or carried (egg, strawberry, bulb: 25 of 60 runs at friction 0.5, 0 at 0.7 and 1.0). The hand notices and stops but cannot prevent it.
- While holding and carrying, a thin rod turns about 12° (one thumb point and two finger points are misaligned).
- A heavy box (a little over 0.2 kg) hangs tilted about 12° in the hand. At put-down it touches the support with its corner first.

**Independent review**: The code of this extension was reviewed in an independent review (2 critical, 7 important) and in a second independent review that looked at its fixes (5 important, 3 minor), and the measurement of the in-hand manipulation was reviewed in a separate independent review; all findings were applied. The code fixed after the second review has not been reviewed again. Note that every time we fixed something, the next review found new defects.
