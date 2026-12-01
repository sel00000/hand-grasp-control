# A - Episode phases, stage machine, termination, drop detection, re-grasp retry (GRIT)

REPO = the root of the GRIT code release (`Grasping_with_Sparse_Taxonomy`, MIT license), as distributed with arXiv:2604.04138.
All paths below are relative to REPO. "CFG" = `pretrained/wuji_hand2_grasping_teacher/config.yaml` (values in force).
Class defaults in `grit/training/rl_envs/grasping_core.py` ("core") are listed only where they differ.
Read-only analysis; nothing was run.

Important scope notes up front
- The bundled Wuji config is a RIGHT hand (`CFG:5 hand_type_list: right`), `dual_hand: true`. Our target is LEFT only; nothing here is left-specific, but the policy/asset is right.
- `with_table: false` (CFG:8): objects lie on the FLOOR (table_height forced 0.0, `grit/training/orchestrator/orchestrator.py:446-447`). `table_height: 0.6` in CFG is unused.
- There is NO Wuji student config and no student checkpoint. `config/training/distill_teacher_to_student.yaml` is for the Tesollo teacher (`:25-30`). Section 8 values are Tesollo-recipe values / class defaults, not Wuji values.

## 1. Timing basics

| quantity | value | source |
|---|---|---|
| sim_dt | 0.005 s | CFG:126, `config/training/base.yaml:291` |
| sim_nstep (physics substeps per control step) | 8 | CFG:375 |
| ctrl_dt (control period) | 0.04 s = 25 Hz (= 8 x 0.005) | CFG:125 |
| MAX_EPISODE_STEPS | 270 steps = 10.8 s (core default 150) | CFG:262, core:789 |
| LIFT_STEP | 90 steps = 3.6 s (core default 75) | CFG:263, core:840 |
| HOLD_STEP | 140 steps = 5.6 s (core default 120) | CFG:264, core:841 |
| LIFT_TARGET_M | 0.10 m | CFG:265, core:842 |
| approach length | 90 steps = 3.6 s | derived |
| lift window length | HOLD_STEP-LIFT_STEP = 50 steps = 2.0 s | derived |
| hold window length | 270-140 = 130 steps = 5.2 s (single attempt, no retry) | derived |
| per-step wrist xyz cap (policy) | 0.015 m/step = 0.375 m/s | CFG:376 xyz_scale |
| per-step wrist rot scale | 0.03 | CFG:377 rot_scale |
| per-step finger delta scale | 0.2 | CFG:378 finger_scale |
| xyz-scale / action-scale curricula | `XYZ_SCALE_TARGET_FRAC: 1.0` = off | CFG:275, core:897 |
| deadzones | `use_deadzone: false` | CFG:381 |

- Retry budget identity: need = LIFT_STEP + (HOLD-LIFT) + RETRY_MIN_HOLD + RETRY_MAX*(RETRY_APPROACH + (HOLD-LIFT) + RETRY_MIN_HOLD) = 90+50+20+1*(40+50+20) = 270 = MAX_EPISODE_STEPS (core:4758-4763; checked at core:4765-4775). So 270 is sized exactly for one full attempt plus one retry.
- Two clocks: `ep_step` (stage clock, can be rewound) and `ep_elapsed` (wall clock, never rewound) - see section 5.
- Observation clock `ep_step_norm = clamp(ep_step / T1, 0, 1)`, T1 = HOLD_STEP + SUCCESS_EARLY_LIFT_HOLD_STEPS = 140+40 = 180 (`OBS_EP_HORIZON_STEPS: 0` CFG:339; core:4730-4743; kernel `grasping_kernels/retry.py:187-202`). The obs `ep_stage` block is 4 floats: [ep_step_norm, onehot(approach), onehot(lift), onehot(hold)] (core:2910, 3018-3021; kernel `grasping_kernels/fd_vel.py:315-347`; stage rule: ep_step>=HOLD_STEP -> 2, >=LIFT_STEP -> 1, else 0).

## 2. Phase table

Stage is purely a function of the tick `ep_step` (`fd_vel.py:338-341`, `_stage_only_kernel` `:364-368`). It is NOT driven by contact or object state in the teacher.

| phase | entry | policy controls | scripted | exit |
|---|---|---|---|---|
| approach (stage 0) | episode reset, ep_step=0 (or retry rewind to ep_step=50) | wrist dxyz (3), wrist drot (6D), finger deltas (n_ctrl), all full scale | nothing in force: `WRIST_SLOW_FACTOR: 1.0` = proximity slow-down OFF (CFG:306-308, core:908-910); wrist target re-anchored to realised pose each step (`grit/util/warp_action.py:344-346`) | ep_step reaches LIFT_STEP=90 (tick only; no condition on contact or distance) |
| lift (stage 1) | ep_step >= 90 | fingers only, delta x STAGE_FINGER_SLOW=0.5 (CFG:310; core default 0.2) | wrist rotation delta forced to 0 and rotation target held (`fd_vel.py:498-505`); wrist dxyz REPLACED by world +z rule (section 3); lift stops when object lift >= 0.10 m | ep_step reaches HOLD_STEP=140 |
| hold (stage 2) | ep_step >= 140 | fingers only, delta x 0.5 | wrist dxyz forced to 0, mocap position target held (`pos_hold=1`), rotation held (`fd_vel.py:507-515`) | MAX_EPISODE_STEPS / early success / failure terminal / retry rewind |

Mode in force: `STAGE_ACTION_JAX_MODE: true` (CFG:309; core default false, core:917). This selects `_stage_action_jax_gate_kernel` (`fd_vel.py:444-553`) instead of `_stage_wrist_lift_kernel`; the call site `_apply_action_curriculum` returns right after the JAX kernel (`grasping_core.py:2821-2844`). The pre-processor is always bound (`core:1158`) and `_action_preprocessor_enabled = True` by default (`warp_action.py:882`); I found no caller anywhere in the repo that turns it off (`grep set_action_preprocessor_enabled`: only the definition), although docstrings (core:188-190) claim evaluate.py disables it. (inference: eval and the pretrained rollout run with the scripted lift ON.)

Stage-gated rules that are NOT active in the Wuji teacher: `_stage_wrist_lift_kernel` (latch, over-band cap, decay by `lift_curriculum_scale`), `_wrist_translation_slow_kernel` (WRIST_SLOW_FACTOR=1.0 turns it off).

## 3. Scripted lift rule in detail

Implementation: `_stage_action_jax_gate_kernel`, `grit/training/rl_envs/grasping_kernels/fd_vel.py:444-553`; launched at `grasping_core.py:2821-2843`; applied by the apply kernel in `grit/util/warp_action.py:329-356`.

Per control step, for a world with ep_step in [90, 140):
1. At ep_step == 90 store `wrist_z_lift0 = wrist z` (`fd_vel.py:495-496`; only used by the opt-in rise cap).
2. Zero the 6 rot6d action entries (wrist rotation frozen, identity delta) and multiply finger actions by `STAGE_FINGER_SLOW` (0.5) (`:498-501`); set `rot_hold=1` when `STAGE_TARGET_HOLD` (true) so the rotation mocap target is not rewritten (`:504-505`).
3. Lift-height gate (because `LIFT_TARGET_INTEGRATE: true`, CFG:312): `lift_z = obj_z - obj_z_spawn`; if `lift_z >= LIFT_TARGET_M (0.10)` -> wrist dxyz = 0, `pos_hold = 1` (hold previous mocap target) (`:524-539`). Also if `LIFT_WRIST_RISE_CAP_M > 0` and wrist rose >= cap since step 90 the same stop fires (`:530-532`). `LIFT_WRIST_RISE_CAP_M` is NOT in CFG, so the core default 0.0 = OFF (core:921).
4. Otherwise (object not yet at 10 cm): `t = ep_step - 90`; `lift = LIFT_ACTION_DIST_M * exp(-LIFT_RAMP_RATE * max(0, LIFT_RAMP_STEPS - t))`, floored at `LIFT_MIN_DIST_M` (`:542-547`). Wrist dxyz action is OVERWRITTEN with `R_wrist^T * [0,0,lift] / xyz_scale` (`:549-553`), i.e. a pure world +z move; `pos_hold = 2` = integrate the mocap target (`:540`).
5. Apply kernel with `pos_hold==2`: `mocap_pos += R_wrist*(dxyz*xyz_scale)`; target z-lead over the realised wrist clamped to `WRIST_TARGET_LEAD_MAX_M` = 0.04 m (CFG:313; core default 0.03) (`warp_action.py:347-355`, assigned core:1169).

Values in force (CFG:266-268): `LIFT_ACTION_DIST_M 0.004`, `LIFT_RAMP_STEPS 5.0`, `LIFT_RAMP_RATE 0.25`, `LIFT_MIN_DIST_M 0.004` (core defaults 0.01 / 5 / 0.5 / 0.01).
- Because LIFT_MIN_DIST_M == LIFT_ACTION_DIST_M, the exp ramp never matters: `lift = 0.004 m` every active step = 0.1 m/s (0.004/0.04 s). Command is 0.004/0.015 = 0.267 of full action scale.
- Time to command 0.10 m: 25 steps = 1.0 s if the wrist realises it; servo lag is compensated by target integration (lead capped 0.04 m). The lift window is 50 steps = up to 0.20 m of commanded rise if the object never reaches 10 cm (no contact check; e.g. empty-handed lift continues to the end of the window; the lead cap keeps the target within 0.04 m of the realised wrist).
- Rise per step 0.004 m world +z. No xy motion, no rotation during lift and hold.
- Lift starts at tick 90 regardless of whether a grasp exists (open-loop in time; only the termination is closed-loop on object height).

Lift assist / anti-gravity:
- `LIFT_DECAY_START_STEP 1e8`, `LIFT_DECAY_END_STEP -1` (-> total 1.5e8 steps; CFG:270-271, 158). `lift_curriculum_scale` decays 1->0 between 1e8 and 1.5e8 (core:2640-2649) but in JAX mode the scale is NOT read (`lift_dist` uses `LIFT_ACTION_DIST_M` directly, core:2833). So the scripted lift stays at full strength through the end of training and at deployment. (Only matters for the non-JAX mode.)
- "Anti-gravity" = upward force `alpha*m*g` on the object only (core:873-882). `ANTIGRAV_ALPHA 0.5`, decay start 0, end 6e7 steps (CFG:272-274). alpha = 0.5*(1-progress), progress = max(step window, success-gate progress) (core:2655-2665) -> reaches 0 by 6e7 of 1.5e8 steps. At the end of training it is OFF (real gravity); last 60 percent of training under real gravity. The bundled policy is therefore trained to hold real weight.
- Other curricula at end: `reward_gate` metric success_rate_lift threshold 0.7 (CFG:299-304) and `reward_start_step 3e7`; `XYZ_SCALE_TARGET_FRAC 1.0` (off).

Hold-phase wrist: target frozen via `pos_hold=1` (keeps the last integrated target; prevents the "measured-anchor ratchet" sag, comment `fd_vel.py:511-512`, core:925-929).

## 4. Termination list

Kernel `_object_grasping_done_kernel` (`grasping_kernels/done.py:219-424`); priority is the elif chain `done.py:375-407`. `ep_step` is incremented inside (`:298`). Names from `REASON_NAME` (`grit/training/rl_env_base.py:725-731`). Training thresholds are the CFG values (CFG:252-262).

| code | name | condition | threshold in force (core default) |
|---|---|---|---|
| 3 | obj_z | `obj_z_world < DONE_OBJ_Z_MIN` | -0.05 m (core -0.10). Overwritten at setup with `table_height - 0.05` = -0.05 with no table (core:1621-1624) |
| 5 | obj_xy | `||obj_xy - spawn_xy|| > DONE_OBJ_XY_DRIFT` | 0.125 m (0.1) |
| 6 | hand_object_touch (crush) | `max single hand-object contact force > DONE_OBJ_TOUCH` | 50.0 (15.0). Unit = touch-sensor force x `force_scale_for_state` (0.01, CFG Training:26; `contact.py:80`); core:750 says "force-scaled units". Raw sensor force ~5000 (inference), i.e. a very loose guard |
| 11 | rest_crush | max force of a taxonomy-"rest" body on the object `> DONE_OBJ_TOUCH_REST` | 5.0 (1e9 = off) - pressing with fingers the taxonomy says not to use |
| 10 | table_crush | weighted floor/forearm impulse `> DONE_TABLE_IMPULSE` | 1e9 = OFF (same as default) |
| 12 | obj_ground | estimated floor support force on object `> DONE_OBJ_GROUND_IMPULSE` | 6.0 (1e9 = off) - object pushed into the floor |
| 7 | obj_fell | `fd_obj_vz < DONE_OBJ_VEL_Z` and `ep_step >= LIFT_STEP` (pose finite-difference z velocity) | -15.0 m/s (core -1.25). -15 is effectively off; a warning demands it be < -3 so retry can happen (core:4776-4779) |
| 9 | hand_obj_far | `||hand_center - object_origin|| > DONE_HAND_OBJ_DIST` | 0.5 m (0.4) |
| 13 | hold_far | `ep_step >= HOLD_STEP` and `best_dist_hc (hand centre to nearest object surface point) > DONE_HOLD_OBJ_DIST` | 0.2 m (1e9 off). This code is converted to a retry if one is available (section 5) |
| 2 | timeout | `ep_step >= MAX_EPISODE_STEPS` in the done kernel; overridden by the elapsed-clock check in retry.py | 270 |
| 4 | wrist_up (flipped wrist) | `R_wrist x-axis world z > DONE_WRIST_X_Z` | 0.9 |
| 1 | success | see section 6 | - |
| 8 | nonfinite | NaN guard in `rl_env_base.py:512` | - |

- Evaluation: `timeout_only=1` in `eval_context`; failure reasons are recorded but do NOT terminate (`done.py:414-424`), each world plays the whole 270-step window (`evaluation.py:104-145`).
- Failure terminals (not success/timeout/13) zero all retry bookkeeping and end the episode (`retry.py:73-80`). Truncation (bootstrapped) only for success, timeout, or `ep_elapsed >= MAX` (core:4821-4828).
- Note: obj_z, obj_xy, obj_fell and hand_obj_far all terminate BEFORE the retry logic can use them, so a real drop that falls off the table or flies away is a terminal failure, not a retry; retry only covers "object stays near but is not held".

## 5. Drop detection and re-grasp retry

Kernel `_retry_early_success_kernel`, `grasping_kernels/retry.py:8-185`, launched from `_collect_success_kernel` right after the success kernel (core:3826, launcher core:4786-4819). Values in force (CFG:329-338):

| knob | value |
|---|---|
| RETRY_ENABLED | true |
| RETRY_MAX | 1 (max retries per world) |
| RETRY_APPROACH_STEPS | 40 |
| RETRY_MIN_LIFT_STEPS | 15 |
| RETRY_MIN_HOLD_STEPS | 20 |
| RETRY_DROP_CONTACT_STEPS | 5 |
| RETRY_LIFT_THRESH_M | -1.0 -> LIFT_SUCCESS_THRESH = 0.05 m (core:4788-4790) |
| RETRY_REQUIRE_CONTACT | true in CFG (core default false); train only (`retry_require_contact` forced 0 in eval, core:4805) |

Signals (post-increment `step = ep_step`, `lift_z = obj_z - spawn_z`, `hand_obj_active` = at least one touch-gated hand-object contact slot):
- Contact latch `grasp_progress = 1` once any contact occurs in this attempt (`retry.py:64-65`); cleared on rewind.
- (R1) drop: counted only for `step >= LIFT_STEP` and `step >= LIFT_STEP + RETRY_MIN_LIFT_STEPS` (= 105): `drop_streak += 1` if `lift_z < 0.05 and hand_obj_active == 0`, else reset to 0; fires when `drop_streak >= 5` (`:135-142`). Earliest fire at step 109/110.
- (R2) never lifted: `step == HOLD_STEP (140) and lift_z < 0.05` (`:143-144`) - this fires even with contact (object touched but not lifted).
- (R3) hold_far (code 13) raised on the same step (`:145-146`).
- Cancel conditions: `retry_count >= RETRY_MAX` (`:147`); `RETRY_REQUIRE_CONTACT and grasp_progress == 0` (never touched the object -> no retry) (`:150`); budget rule below.
- Budget rule: `need = RETRY_APPROACH + (HOLD-LIFT) + RETRY_MIN_HOLD = 40+50+20 = 110`; trigger cancelled if `MAX_EPISODE_STEPS - ep_elapsed < 110`, i.e. a retry needs `ep_elapsed <= 160` (`:153-155`).
- The retry check is skipped on the window-end step and on early success; failure terminals (3,5,6,7,9,10,11,12) other than 13 return before it.

Rewind (`:159-177`): `ep_step := max(0, LIFT_STEP - RETRY_APPROACH_STEPS) = 50`; `retry_count += 1`; `drop_streak = 0`; `grasp_progress = 0`; `bonus_streak = 0`; `lift_hold_streak = 0`; `lift_reached = 0`; diagnostic `retry_fired = 1`; a coincident hold_far done is cancelled. After the rewind the world is in stage 0 again for 40 steps (steps 50..89), then lift (90..139) and hold (>=140) run again; the hold must keep >= RETRY_MIN_HOLD=20 steps.

What is NOT reset on a retry (inference from the kernel touching only the listed buffers; no reset call): object pose (stays where it fell, no respawn, spawn anchor `obj_p_init` unchanged so lift is still measured from the original spawn height), hand/arm pose (wrist mocap keeps its current, possibly raised, target; approach re-anchors to the realised wrist), finger posture, grasp command (taxonomy template, target_R, dynamic target point), history, `ep_elapsed`. Retry count lives in the same world, max once.

Wall time vs stage clock: `ep_elapsed` is incremented every step (`retry.py:52`) and is NEVER rewound; episode timeout is `ep_elapsed >= MAX_EPISODE_STEPS` (`:103-131`), which also resets all counters in training (comment `:117-124` explains a 1-step-episode trap if not). `ep_step` is the stage clock that drives the stage one-hot, the scripted lift, `LIFT_STEP`/`HOLD_STEP` comparisons and the `ep_step_norm` obs. Success band at window end also uses elapsed (covers rewound worlds).

Student version of retry: `RETRY_RESET_STUDENT_STAGE` (retry fired rewinds the obs-driven stage to 0, section 8).

## 6. Success definitions

1. Strict success (reported as `success_rate_strict` / `success_rate`; `evaluation.py:154-205`): at the END of the 270-step eval window `bonus_streak >= SUCCESS_STREAK_MIN` = 70 (CFG:317; core default 50). `bonus_streak` counts consecutive steps with `bonus_active` and is zeroed on any miss and on done (`done.py:451-475`).
   - `bonus_active = (raw_lift >= 1.0) AND (hand_obj_active == 1)` (`done.py:478-504`), where `raw_lift = clip(lift_z / LIFT_TARGET_M, 0, 1)` (`reward_terms.py:1177-1184`), so numerically: object >= 0.10 m above spawn (one-sided, no upper band) AND at least one touch-gated contact slot active. ENV.md says "fingers on the target band with contact"; I found no taxonomy-band test in the gate itself (the taxonomy coupling enters through `COVERAGE_BONUS_COUPLING` in the reward, CFG:322, not through the success flag).
   - So strict success needs 70 consecutive steps (2.8 s) at >= 10 cm with contact ending exactly at step 270. Hold starts at step 140; the lift must reach 0.10 m by step 200 at the latest (270-70).
2. Lift success (`success_rate_lift`, `eval_success_masks`, core:3837-3849): `obj_z - spawn_z > LIFT_SUCCESS_THRESH` = 0.05 m at the final eval step only (CFG:320).
3. Training early success (`SUCCESS_EARLY_ENABLED true`, train only; `early_on = enabled and not eval_mode`, core:4793; `retry.py:82-100`):
   - strict: `bonus_streak >= SUCCESS_STREAK_MIN (70)` -> done, reason 1 (`out_early=2`);
   - lift-hold: `lift_hold_streak >= SUCCESS_EARLY_LIFT_HOLD_STEPS (40)` where the streak counts consecutive steps with `ep_step >= HOLD_STEP and lift_z >= 0.05` (`retry.py:68-71`, CFG:338). Earliest: ep_step 180 (140+40). `out_early=1`.
   - success resets all counters; truncation -> bootstrapped like a time limit (core:4821-4828).
4. Window-end band success (train only): at `ep_elapsed >= 270`, success if `|lift_z - 0.10| <= SUCCESS_LIFT_TOL_FRAC * 0.10` = 0.04 m (CFG:319 0.4; core default 0.10), i.e. lift in [0.06, 0.14] m (`retry.py:103-110`, `out_early=3`). The done-kernel version `_object_grasping_success_kernel` (`done.py:427-475`) is suppressed because `SUCCESS_DONE_PROMOTION: false` (CFG:324).
5. Evaluation never ends an episode early and never promotes (`eval_mode` disables promotion, `core:3822`; early success off; require-contact off; retry stays ON). Reset draws are pinned by `EVAL_RESET_SEED 12345` (CFG:243). Paper "lift >= 5 cm held 3 s" corresponds to code constants LIFT_SUCCESS_THRESH 0.05 and (70 steps x 0.04 s = 2.8 s) strict streak, and 40-step (1.6 s) lift-hold early success - not exactly 3 s.

Reward-side lift bonus: `W_LIFT_SUCCESS_BONUS 2.0` (CFG:321): bonus every step with raw_lift >= `LIFT_SUCCESS_THRESH/LIFT_TARGET_M` (core:965-969).

## 7. Episode reset / initial conditions

Per-episode sampling happens in a captured GPU reset graph: object kernel -> forward -> wrist kernel -> forward (`grit/training/orchestrator/base.py:3552-3630`, called with only `table_height` from `grit/training/rl_env_base.py:1009-1011`, so the defaults of `capture_warp_pose_init_kernels` (base.py:3553-3565) are in force; CFG `Training.xy_offset_range [-0.001,0.001]` is not read - `grep xy_offset_range` finds no consumer in grit/).

Object placement (`_grit_warp_obj_pose_init_kernel`, base.py:2931-... kernel at `:160-215`, defaults `base.py:3555`):
- x, y ~ U(-0.2, 0.2) m each (independent), z = table_height (0) + variant min-z + 0.001 m clearance, identity quaternion, velocity zeroed. Object lies on the floor in its canonical rest pose (no z-rotation sampling). 30 YCB-like variants assigned per world (`obj_idx`, CFG:98-121 list).

Initial hand pose (`_grit_warp_wrist_pose_init_kernel`, base.py:216-389), defaults from base.py:3557-3565:
- Target vertex on the object: random point of the object point cloud (`pt_idx` uniform).
- Branch default (90 percent, 1 - palm_facing_y_up_prob=0.1): direction `cd = normalize(U(-0.4,0.4), U(-0.4,0.4), U(0.1,0.5))` from the target point (always above-horizontal, elevation >= ~11 deg); distance `offset_d ~ U(0.2, 0.35)` m; hand-centre position = target + offset_d*cd, z clamped to >= table_height + 0.12 m; hand-centre x axis points at the target; roll about x ~ U(-pi, pi); then +/-30 deg rpy noise per axis on the wrist rotation (`:329-376`).
- Branch special (10 percent): wrist Y axis = world up, palm facing the object horizontally; wrist z = U(0.10, 0.20) m above the table, xy at object-xy minus (object xy radius + U(0.10, 0.15) m) along a random azimuth in [-pi, pi]; no noise (`:279-328`). (The `warp_wrist_pose_init_kernel` method defaults are 0.2 / (0.10,0.25) / (0.03,0.10), but the captured call uses 0.1 / (0.10,0.20) / (0.10,0.15).)
- The hand therefore starts roughly 20-35 cm from the object surface point, facing it, floating (not on the arm), with random roll.

Initial finger posture (`grit/training/hand_init.py`, `HAND_INIT_OPS["wuji_hand2"]` `:229-237`; `_finger_init_kernel` `:64-120`; `randomize_finger_init: true` CFG:379):
- Each finger joint sampled U(joint_low, joint_high), then per-joint multipliers: thumb DOF0 override U(-0.4, 0.5) (cmc flex), DOF1 override U(-1.4, -0.7) (cmc abd), thumb DOF2-3 x 0.1 (nearly extended), all four fingers x 0.3, finger abduction DOF x 0.1 additional (cumulative 0.03). Result: a loosely open hand with random slight curl, not a taxonomy pre-shape. `ctrl` is set equal to qpos so the servos do not snap back (`:115-120`).
- Taxonomy pull (curriculum): `FINGER_INIT_TAX_PULL_PROB 0.6`, ratio ~ U(0.2, 0.6) (CFG:240-242): with prob 0.6, `qpos += ratio * (template - qpos)` toward the episode's taxonomy template, ctrl synced (`fd_vel.py:147-187`, applied core:4184-4203). So 60 percent of episodes start 20-60 percent of the way to the template; 40 percent start from the random open hand.

Grasp command sampling (`_post_cond_update_hook`, core:4074-4208; kernels `grasping_kernels/target_sampling.py`):
- Taxonomy: with prob `TAXONOMY_PROB 1.0` (CFG:236) draw `tax_idx ~ uniform(n_tax)` once per episode; sets both `target_qpos` (template) and `specific_finger_link_mask` (core:4094-4107). `TAXONOMY_SIZE_CONDITIONED false` (CFG:245), so no object-size filter. (Number of taxonomies for Wuji not read.)
- Target wrist orientation `target_R` (target_sampling.py:12-72): derived from the INITIAL wrist orientation, not from the taxonomy dataset: heading = normalize(R_wrist*hc_col0 + U(-0.2,0.2)^3), z_world similarly from col2, orthonormalised, then rolled about the heading axis by U(-pi/6, pi/6) = +/-30 deg. So the target orientation is "the starting hand orientation plus small noise"; the hand is already roughly facing the object, and the policy must keep or correct it.
- Target point on the object: at reset, nearest object-surface point to the wrist + U(-0.02, 0.02) m noise (`TARGET_PNT_NOISE_M 0.02`, CFG:237; target_sampling.py:75-120). With `TARGET_PNT_DYNAMIC true` it is overwritten every control step with the surface point nearest the hand centre + U(-0.001, 0.001) m (CFG:238-239; core:3195-3205; `fd_vel.py:123-144`). So the "target point" is dynamic, not a fixed grasp point.
- `DYNAMIC_TARGET_ENABLED false` (CFG:325): no mid-episode target switch.
- Spawn pose anchors `obj_p_init`, `obj_R_init` snapshotted at episode reset (target_sampling.py:123-143), used for lift, xy drift, `obj_pose_diff`.

## 8. Student's observation-driven stage machine

Scope: `grit/training/rl_envs/grasping_student.py`, `grasping_kernels/student_view.py:409-474`, `scripts/distill.py`. Teacher config of the distill recipe is Tesollo (`config/training/distill_teacher_to_student.yaml:25-30`); no Wuji student exists.

States: 0 = approach, 1 = lift, 2 = hold; monotone within an episode (`student_view.py:432`, "advances monotonically"); reset hook zeroes it (`grasping_student.py:353-360`).

Transitions (`_student_stage_kernel`, `student_view.py:448-474`):
- 0 -> 1: `best_dist_hc < stage_hc_dist_m` (hand centre to nearest object surface point) for `stage_near_ticks` consecutive control steps; class defaults 0.06 m and 5 ticks (`grasping_student.py:48-49`); the real values are written by `stage_autocal` into the checkpoint config. Optional contact gate `student_stage_touch_gate` (default false, threshold 0.02): near additionally requires `mean|torque_proxy| > touch_thresh` (`:451-456`; `torque_proxy` = commanded minus measured joint angle, i.e. computable on real hardware with encoders only). At the 0->1 step the wrist z is stored as anchor (`:462`).
- 1 -> 2: lift above `stage_lift_m = stage_lift_frac * LIFT_TARGET_M` (default frac 1.0 -> 0.10 m; recipe sets `stage_lift_frac: 1.0`, distill yaml:49, overwritten by autocal if fitted). Signal: object z rise over spawn (`obj_z - obj_p_init_z`) when fully tracked; wrist z rise over the anchor when `tracking_free` or `student_track_approach_only` (`_use_proxy`, `grasping_student.py:459`, `student_view.py:466-470`). The recipe uses `student_track_approach_only: true` (distill yaml:51), so the wrist-z proxy is used.
- Output: the stage is written as a scalar 0/1/2 into obs column `ep_stage_start + 1` (`grasping_student.py:313`, `student_view.py:474`).
- Observed quirk: the env's `ep_stage` block is 4 floats [ep_step_norm, onehot0, onehot1, onehot2] (core:2910). The student kernel overwrites only column +1 (the first one-hot slot) with the scalar stage; columns +2 and +3 keep the TEACHER tick-based one-hot, and `student_drop_ep_step` only zeroes column +0 (`grasping_student.py:260-265, 503-507`). I found no other masking, so the "deployable" student obs still appears to carry the tick-based stage one-hots for lift/hold (inference; not verified numerically). A real deployment would have to supply or zero these columns consistently.
- The scripted lift in simulation still follows the env tick (`ep_step`, section 3). The student's obs stage machine only changes what the policy SEES; it does not start or stop the scripted lift. On hardware the controller must implement the lift trigger itself.

`stage_autocal` (`scripts/distill.py:196-311`, called `:587-605`; yaml `stage_autocal: enabled: true`, distill yaml:162-163):
1. Roll the TEACHER for one full episode (T = MAX_EPISODE_STEPS, all worlds, no reset), recording per step: hand-centre-to-surface distance, wrist z, object lift, GT contact flag, and (if touch gate) mean |torque_proxy|.
2. GT transition times: t1* = first step with contact sustained 3 steps (fallback lift > 5 mm); t2* = first step with object lift > LIFT_TARGET_M. Valid worlds: t1*>=0, t2*>=0, t2*>t1*; needs >= max(32, N/20).
3. Grid search over `dist_grid [0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12]` x `ticks_grid [1,2,3,5,7,10]` (x `touch_grid [0.005..0.08]` if the touch gate is on) minimising median |predicted t1 - t1*| + 200 * miss-rate.
4. If tracking-free / approach-only: second grid over the wrist-z proxy `lift_grid [0.03,0.05,0.07,0.08,0.10,0.12,0.15]` m minimising |t2_pred - t2*| (anchor = wrist z at t1*).
5. Results are stored into the env and `cfg.Training.stage_hc_dist_m / stage_near_ticks / stage_lift_frac` (`:592-602`), which must travel with the checkpoint (`docs/DISTILL.md:58-65`).

Blind-after-grasp gate (`grasping_student.py:694-713`): terms zeroed once blind: `site_pcd_err, hand_center_pcd_err, lift_target_vec, bps_feature` (BLIND_TERMS_DEFAULT, `:26-27`); always zeroed: `obj_pose_diff`, plus the 6 object channels of `fd_vel` (`student_blind_fd_vel_obj`), and `obj_ground_force` (`:25-29, 623-629, 712-713`). Gate: `student_blind_near_m` > 0 = latch when `best_dist_hc < near_m` stays on for the episode (class default 0.03 m); `<= 0` = blind while obs-stage >= 1 (`keep = stage < 1`, `:702-707`). The recipe yaml sets `student_blind_near_m: 0.0` (distill yaml:55; ENV/DISTILL.md say the bundled run used it), so blind starts when the obs stage leaves approach (0.06 m x 5 ticks class default or autocal result). Modes `zero` (default) or `attach`.

Re-grasp head (`distill.py:155-179, 644-670`; `grasping_student.py:694-700, 369-396`):
- Label: `regrasp_label = (stage >= 1 and no hand-object contact) or (stage >= 2 and object lift < LIFT_SUCCESS_THRESH 0.05 m)` (`:699`). Uses simulator ground truth, training only.
- Head input: `joint_qpos, torque_proxy, student_hist` (distill yaml:126); BCE loss, `aux_regrasp_coef 1.0`, `pos_weight 3.0`; threshold sigmoid > 0.5; `student_hist_k 3` (frames of [joint_qpos, torque_proxy, last action]).
- Deployment rewind: `REGRASP_STAGE_RESET_SOURCE: pred` (class default `gt`; recipe sets `gt` for training, pred at eval/after RL, distill.py:906-910): `_regrasp_pred_streak` counts consecutive steps with pred > 0.5; when `streak >= REGRASP_PRED_CONSEC` (10 steps = 0.4 s) AND the obs stage >= 1, set the obs stage to 0, `near_cnt = 0`, streak 0 (`:371-384`). This only rewinds the OBSERVED stage; the simulation clock `ep_step` (hence the scripted lift) is not rewound by the prediction. Source `gt` rewinds the obs stage when the true env retry fires (`RETRY_RESET_STUDENT_STAGE`, `:388-396`); `both` is possible.
- Optional shaping: `W_REGRASP_BONUS 1.0` = bonus when a retry has happened and the object is held (contact and lift >= 0.05) (`:678-692`).
- Reported results in docs for a different hand (Mimic P0.50): teacher 0.866 strict / 0.925 lift, DAgger student 0.850 / 0.899, DAgger + hybrid RL 0.863 / 0.909 (`docs/DISTILL.md:52-56`); not bundled.

## Unknown / not found

- Wuji student: no student checkpoint, no Wuji distill config; autocal outputs for Wuji (stage_hc_dist_m, stage_near_ticks, stage_lift_frac) do not exist in the repo. Looked: `pretrained/`, `config/training/*.yaml`, `docs/DISTILL.md`.
- Number of taxonomy rows for the Wuji hand and which of them are active: not read (hand data files not opened).
- Exact meaning/units of `hand_obj_active_wp` (touch threshold `TOUCH_EPS 1e-4`, CFG:235; `GATE_CONTACT_BY_TOUCH true`) not traced into the contact kernel.
- Whether the real-time `fd_obj_vz` and friction values matter for obj_fell: not needed since threshold is -15 m/s.
- Raw newton value of `DONE_OBJ_TOUCH 50`: sensor-unit conversion not verified (stated as inference).
- How `evaluate.py` / `eval_success.py` treat the action pre-processor toggle (docs say OFF by default; no code call found in scripts/ for `set_action_preprocessor_enabled`). Could not run to confirm.

## Differences from the paper / docs

- Wrist command: apply kernel sets `mocap = realised wrist pose + delta` (re-anchor each step, `warp_action.py:344-346`), not `target = previous target + delta`; accumulation of the target happens only with `pos_hold=2` (scripted lift) and the stage hold uses `pos_hold=1`. The paper summary "targets accumulate" is true only for finger deltas? Finger: `ctrl = qpos + delta*finger_scale` (`warp_action.py:313`, also re-anchored to measured). So both are realised-anchor in the code.
- Paper: lift/hold success "lifted 5 cm and held 3 s". Code: lift success = 5 cm at final step; strict = 70-step streak at >= 10 cm with contact; early lift-hold = 40 steps >= 5 cm in hold.
- ENV.md: "LIFT_WRIST_RISE_CAP_M (opt-in)" - confirmed OFF for Wuji (not in CFG, default 0.0).
- ENV.md: strict success "fingers on the target band with contact": the code gate is only lift >= LIFT_TARGET_M plus any touch-gated contact; no band on fingers.
- ENV.md says the student's stage replaces the clock; in code only the observed stage changes, the sim's scripted lift still uses the env tick, and the one-hot slots +2/+3 of `ep_stage` may still carry the tick stage (section 8).
- ENV.md table says lift is scripted "until the object is LIFT_TARGET_M up"; code also stops integrating after the 50-step window and keeps the lift independent of grasp state (no contact precondition).
- Paper/README describe a grasp command g = (taxonomy, target wrist orientation) from the planner; in the code the target wrist orientation is auto-derived from the initial wrist orientation (+/-30 deg roll, +0.2 vector noise) and the target point is dynamic nearest-surface point.
- Class docstring at core:152-162 (done priority list) is outdated; the real priority chain is in `done.py:375-407`.
- CFG `Training.xy_offset_range [-0.001, 0.001]` is ignored; actual object spawn xy range is +/-0.2 m.
- Config is a right hand; the task here is left.

## Implications for a real pick-carry-place controller

- Phase logic should be a closed-loop state machine, not a clock: approach -> (grasp close) -> lift -> hold/carry -> place. GRIT's teacher is clock-driven (ticks 90/140) and the lift starts at tick 90 whether or not fingers are on the object; a real controller must gate lift on a grasp-established signal (e.g. finger stall via `torque_proxy` > threshold for N ticks, or the student's distance x ticks rule with the touch gate) rather than time.
- Reproduce the scripted lift as an explicit Cartesian rule: +z only, 0.004 m per 40 ms tick (0.1 m/s), rotation frozen, xy frozen, fingers' command scaled by 0.5, target integration with a z-lead cap (0.04 m) and stop at lift = 0.10 m; the arm IK/impedance layer must supply the "weld keeps pulling" behaviour (hold the commanded target, do not re-anchor to the measured pose or the wrist sags).
- Replace the object-height stop (needs object pose) by an observable: hand/wrist z rise + continuing contact/stall signals, or an external tracker; GRIT's student used wrist-z rise of ~0.10 m (autocal fits 0.03-0.15 m) after the touch.
- Drop/failed-grasp detection to implement: (a) no contact for >= 5 ticks (0.2 s) after >= 15 ticks of lift while lift < 5 cm; (b) not lifted by the end of the lift window; (c) hand-to-object surface distance > 0.2 m during hold. On hardware (no object contact flags) use finger torque_proxy/stall plus joint-position drift, which is what the student's re-grasp head does (10 consecutive positives = 0.4 s).
- Retry policy: rewind to a 40-tick (1.6 s) approach segment, max 1 retry, only if >= 110 ticks (4.4 s) of budget remain and the object was touched; the object and arm are NOT reset, so the controller must be able to re-approach from the lifted pose and cope with an object that has moved. Real controller needs an explicit open-hand/back-off step before re-approach (GRIT relies on the policy to do it).
- Keep wall time and phase clock separate (ep_elapsed vs ep_step) for budget/timeouts; add place and release phases and their termination conditions, which GRIT lacks entirely (episode ends in hold; no lowering, release or retreat).
- Failure watchdogs worth copying: crush (max contact force), object z / drift, hand-object distance 0.5 m, wrist-flip. Thresholds were tuned for a simulator (crush at 50 force-scaled units is very loose); recalibrate for real force sensing and the real hand.
- Initial conditions to reproduce at deployment start: hand 20-35 cm from the object, palm toward it, loosely open fingers with small random curl; the policy was never trained from a rest/home pose of an arm or with the object at table height with a table (floor only, +/-0.2 m xy spawn), so a pre-positioning / pre-shaping layer is needed.
- Blind carrying is a design decision of GRIT's student: the object obs are zeroed after the stage leaves approach, so during carry only proprioception and history (3 frames) keep the grasp; consider keeping any available object/tactile signal during carry/place for the real controller.
- The student obs stage may leak tick-based one-hots (section 8): when building a deployable stack either zero those inputs in training or define them from the same state machine used at run time.
