# D - Rewards, contact / force metrics, constraints, curriculum, PPO, evaluation, randomisation (GRIT, Wuji teacher)

Citation prefixes (all relative to REPO): `K/` = `grit/training/rl_envs/grasping_kernels/`, `CORE` = `grit/training/rl_envs/grasping_core.py`,
`TEA` = `grit/training/rl_envs/grasping_teacher.py`, `CFG` = `pretrained/wuji_hand2_grasping_teacher/config.yaml`.
"In force" = value in CFG (which overrides class defaults). The Wuji CFG is byte-identical to the Tesollo teacher CFG except hand name / run tag / wandb name
(`diff` of the two files, 3 lines differ) - so every reward weight, constraint and PPO value below is shared by all six hands.
Units: `ctrl_dt` = 0.04 s (25 Hz control), `sim_dt` = 0.005 s, 8 substeps (CFG:`ctrl_dt`, `rl_env.sim_nstep`).

## 1. Reward mixer

All per-step terms come from weight-free kernels (K/reward_terms.py, K/contact.py); weights are applied in ONE kernel `_object_grasping_reward_mix_kernel` (K/mixer.py:18-407).
Code is the authority; the docstring in CORE:94-128 and ENV.md describe an older form (see "Differences").

Assembly (K/mixer.py:198-394), plain text:
```
hand_ineq_coeff = r_wrist_dir * r_wrist_vel * r_ctrl * r_smooth                       (:216)
obj_ineq_coeff  = r_obj_vel * r_obj_xy * r_obj_R                                      (:222)
ineq_coeff      = raw_mimic * obj_ineq_coeff * hand_ineq_coeff * r_contact_ratio_eff * torque_term   (:246)
r_hand_process  = (r_approach + r_finger + r_face_dir + cov) * ineq_coeff             (:248)
r_hand_reward   = r_hand_process + r_mimic_qpos_err + r_mimic_naive + r_finger + r_wrist_dir   (:249)  [last 4 are NOT gated]
r_obj_process   = r_lift * r_hand_process      (r_lift = 0 before ep_step < LIFT_STEP)  (:255-258)
bonus_group     = (r_contact_dir + r_contact_pos + r_affordance_pos + r_force_closure + r_sem_contact) * r_hand_process  (:316)
penalty_group   = r_contact_neg + r_affordance_neg + r_self + r_self_imp + r_table + r_table_imp + r_obj_touch + r_obj_table  (:317-320; each already negative)
bonus           = W_BONUS * GRASP_BONUS_VALUE * min(streak+1, cap) * cov   (only when bonus_active)  (:324-330)
r_lift_success  = W_LIFT_SUCCESS_BONUS * cov   (ep_step >= LIFT_STEP and raw_lift > LIFT_SUCCESS_THRESH/LIFT_TARGET_M)  (:336-339)
r_violation     = -W_VIOLATION_PEN on a step whose done_reason not in {0, timeout, success}  (:388-392)
total  = (r_hand_reward + r_obj_process + bonus_group + penalty_group + bonus + r_lift_success + r_violation) * REWARD_DT   (:394)
reward = clip(total, MIN_REWARD, MAX_REWARD); non-finite -> MIN_REWARD (:401-407)
cov    = (1 - c) + c * ratio^p,  c = COVERAGE_BONUS_COUPLING = 1.0, p = COVERAGE_BONUS_EXP = 2.0  -> cov = contact_ratio^2   (:231-236)
r_contact_ratio_eff = W_CONTACT_RATIO * raw_contact_ratio  (* CONTACT_RATIO_LIFT_BOOST = 1.0 after LIFT_STEP, i.e. no boost)  (:242-244)
```
Values in force: REWARD_DT = 0.1, MIN_REWARD = -10, MAX_REWARD = 50 (CFG:handler). Then PPO sees rewards divided by a running return-std (section 6).

Consequences of the structure (read from the code):
- Multiplicative gating exists but is a PRODUCT of many coefficients, not the paper's `r_h*alpha_h + r_o*alpha_o`. The gate `ineq_coeff` contains `raw_contact_ratio` (fraction of taxonomy-active FINGER groups touching the object). With zero contact, `ineq_coeff = 0`, so `r_approach`, `r_face_dir`, the coverage term, lift and all positive contact terms are zero. Only the ungated pieces survive: `r_finger` (0.5*exp(-10*d^2)), `r_wrist_dir`, the two mimic penalties, and the (negative) penalty group. Approach reward therefore only matters once at least one active finger touches (inference from :246-248; the docstring omitted the contact-ratio factor).
- `r_lift` is multiplied by `r_hand_process`, so lift credit needs approach/finger/contact quality and low wrist/object velocity at the same time.
- Stage dependence: approach = `ep_step < LIFT_STEP` (90); lift = 90..140; hold = 140..270 (CFG: LIFT_STEP, HOLD_STEP, MAX_EPISODE_STEPS). Only these explicit stage switches in the mixer: `r_lift` and `r_lift_success` are 0 before LIFT_STEP (:255-257, :337); the touch penalty is multiplied by TOUCH_PEN_LIFT_SCALE = 0.3 from LIFT_STEP on (:288-290); `CONTACT_RATIO_LIFT_BOOST` = 1.0 so it is inert. The `bonus` needs `raw_lift >= 1` (object >= LIFT_TARGET_M = 0.1 m up) AND >= 1 touch-gated hand-object contact (K/done.py:479-504; no force or finger-set condition). All other terms are stage-independent.
- Wrist rotation/xyz in lift and hold are scripted, not learned (section 5), so wrist-related terms are mostly active in the approach stage.

## 2. Term table (weights/kernels in force for the Wuji teacher; CFG:handler)

| term | formula (kernel) | K_* | W_* in force | gating / notes |
|---|---|---|---|---|
| approach | `exp(-K*d)`, d = L2(hand-centre, object body origin) (K/reward_terms.py:53-67) | 15.0 | 1.0 | inside `r_hand_process` (contact-gated) |
| finger | `exp(-K*link_dist)`, link_dist = weighted mean of squared site-to-nearest-object-point distances over taxonomy-active sites (:231-261) | 10.0 | 0.5 | ALSO added ungated (:249) and inside process |
| face dir | weighted mean over active sensors of `max(0, <face_dir, unit(site->nearest pt)>)` (:315) | - | 0.3 | in process |
| mimic (RBF coefficient) | `exp(-K*mimic_mse)`; mse = sum_active relu(abs(ctrl-q_tax)-0.6)/(1+n_act) + sum_rest relu(abs(.)-0.2)/(1+n_rest) (:874-982); diff uses commanded ctrl (MIMIC_ON_CTRL true) | 3.5 | multiplies `ineq_coeff` (weight-free) | MIMIC_ACTIVE_DEADZONE 0.6 rad, MIMIC_REST_DEADZONE 0.2 rad |
| mimic error | `-W_MIMIC * mimic_mse` | - | 0.01 -> 0.1 (ramp, sec.5) | ungated additive |
| mimic naive | `-W_MIMIC_NAIVE * sum_rest abs(ctrl-q_tax)` (no deadzone, rest joints only) | - | 0.01 -> 0.05 (ramp) | ungated additive |
| wrist dir | `exp(-K*(ang_x+ang_y)/2)`, angles of hand-centre x,y axes vs frozen target frame (:1057-1060) | 0.25 | 1.0 | additive (ungated) AND factor of hand_ineq_coeff |
| wrist vel (stationarity) | `exp(-K*(|v|^2 + 0.1|w|^2))`, finite-difference wrist velocity (:1097-1099) | 0.25 | 1.0 (`W_VEL`) | factor of hand_ineq_coeff; VEL_ANG_WEIGHT 0.1 |
| ctrl cost | `exp(-CTRL_COST*|action|^2)` | - | CTRL_COST 0.001 | factor |
| action smooth | `exp(-K*|a_t - a_{t-1}|^2)` | 2.0 | - | factor |
| object vel | `exp(-K*(sum clip(v_rel,+-1)^2 + 0.01*sum clip(w_rel,+-1)^2))`, wrist-relative (:1141-1148) | 0.5 | 1.0 | factor of obj_ineq_coeff (slip inside the grasp is penalised, joint motion is not) |
| object xy drift | `exp(-5*|dxy|)` (OBJ_DIST_PENALTY_COEFF = -5.0) (:1242) | - | 1.0 | factor |
| object upright | `exp(-5/2.5*(1-clip(R[2,2],0.1,1)))` | - | 1.0 | factor |
| lift | `clip(lift_z/LIFT_TARGET_M, 0, 1)`, LIFT_TARGET_M = 0.1 (:1177-1184) | - | 5.0 | `ep_step >= 90`; multiplied by r_hand_process |
| lift success bonus | flat bonus when lift > 0.05 m | LIFT_SUCCESS_THRESH 0.05 | 2.0 * cov | `ep_step >= 90` |
| streak bonus | `W_BONUS*GRASP_BONUS_VALUE*min(streak,70)*cov` | - | 0.1 * 0.1 | cap = SUCCESS_STREAK_MIN = 70 (max 0.7*cov per step before dt) |
| contact dir | `sum_k cos(face_k, contact_normal_k) * (+-slot_w_k) / n_active` (signed, rest slots negative) (:439, :639) | - | 3.0 | bonus group |
| contact pos | CONTACT_POS_SUM true: `sum_active in_contact * [cos>0] * slot_w` (no normalisation; scale grows with number of active slots) (:627, :645) | - | 5.0 | bonus group; CONTACT_POS_BINARY_COS true |
| affordance pos | `sum_active [cos>0] * impulse * slot_w`, impulse = |F_k| * force_scale_for_reward (0.1) (:628) | - | 0.1 | bonus group |
| force closure | `exp(-K*||[sum F, sum r x F]||)`, 0 if no contact (:738-743) | 0.25 | 3.0 | bonus group |
| sem recall / precision / F1 / IoU | slot set metrics, see sec.3 | - | 3.0 / 1.0 / 3.0 / 1.0 | bonus group (max sum 8) |
| contact ratio | active finger groups touched / active finger groups | - | 1.0 | factor of ineq_coeff and (squared) in `cov` |
| contact neg | `-sum_rest 5.0(CONTACT_NEG_SCALE) * in_contact * slot_w` (:630) | - | 0.5 (class default 10.0) | penalty; NOT in the CFG Lagrangian list |
| affordance neg | `-sum_rest |F_k|*0.1*slot_w` (:631) | - | 0.5 | penalty |
| self collision | `-W * sum slot_w` over self-contact slots; impulse term = mean(|F|*0.1*slot_w) over ALL slots (K/contact.py:247-274) | - | W_SELF_COLL 1.0 (+lambda), W_SELF_IMPULSE 0.1 (+lambda) | Lagrangian |
| hand/forearm vs floor | same form for table-contact slots + forearm touch sensor (K/contact.py:330-366) | - | W_TABLE_CONTACT 1.0 (+lambda), W_TABLE_IMPULSE 0.1 (+lambda) | Lagrangian; discounted x0.2 when contact_ratio >= 0.5 (TABLE_PEN_OBJ_CONTACT_SCALE 0.2 / MIN_RATIO 0.5; K/contact.py:369-390) |
| table impulse derivative | post-mixer add | - | W_TABLE_IMPULSE_DERIV 0.1 (TABLE_IMPULSE_DERIV_CLIP 0.0) | CORE:3777 |
| object touch (gentle) | `-W_eff * max(0, F_touch - (5.0*m*g*0.01 + 0.5))` (:294-300), W_eff = W*0.3 once ep_step >= 90 | OBJ_TOUCH_FREE_WEIGHT_K 5.0, ALPHA 0.5 | W_OBJ_TOUCH base 0.0 + lambda (max 4.0) | Lagrangian only |
| object-table force | `-W * max(0, F_ground - (k*mg + alpha))`; k = alpha = 0 in force, so no free allowance (:309-315) | - | 0 -> 20 (ramp 60M..120M) | not stage-gated in the mixer |
| finger height | dense penalty for finger sites near floor (CORE:3756) | margin 0.015 m | 0.01 | post-mixer |
| wrist height | - | margin 0.05 | 0.0 (off) | |
| joint limit | on PRE-clamp commanded finger target (CORE:3714-3732) | margin 0.05 | 0.1 | post-mixer |
| violation | `-W_VIOLATION_PEN` on failure terminals | - | 0.01 (class 5.0) | times REWARD_DT = 0.001, negligible |
| torque balance | coupling | - | 0.0 (off) | |

Notes: base values W_TABLE_CONTACT 1.0 and W_TABLE_IMPULSE 0.1 are the CFG values; class defaults in CORE differ in places (e.g. W_CONTACT_NEG 10.0 :505, W_VIOLATION_PEN 5.0 :642, K_ACTION_SMOOTH 1.0 :648) and are overridden by CFG.
The `table` here is the FLOOR: CFG:`Training.with_table: false` (floor_simple_white.xml); the object rests on the floor (K/done.py REASON 12 "obj_ground" text, CORE `_floor_z`). The Lagrangian "table" penalties therefore penalise hand/forearm contact with the floor.
Per-slot weights `slot_w` (finger_contact_weights, grit/training/orchestrator/base.py:1495-1541): for wuji_hand2 tip sites x0.5 (thumb tip x0.75), normalised to mean 1, then palm and forearm x4 (resulting scale about palm 4.6, proximal/medial 1.15, tips 0.58, thumb tip 0.86; quoted for tesollo-type layout in the docstring :1457).

## 3. Contact and force quantities

Sensors (MuJoCo-Warp `sensordata`, per hand body "slot"; `Opt.contact_sensor_maxmatch: 96` CFG, `con_per_env: 150`):
- Contact packet per slot, 10 floats: `[found(0), force xyz(1:4), position xyz(4:7), normal xyz(7:10)]` (K/reward_terms.py:447-453, K/contact.py:93). Families: hand-object, self-collision, hand-table (floor), plus standalone fore-arm touch sensor and an object touch sensor set (CORE:2131-2200, 2344).
- A paired MuJoCo `touch` sensor (sum of normal force on the pad) is used only as a GATE: slot accepted when `found > 0.5` and `touch > TOUCH_EPS` (1e-4; GATE_CONTACT_BY_TOUCH true) (K/contact.py:82-86). The force VALUE is the norm of the packet force vector times a scale.
- Scales: `Training.force_scale_for_state = 0.01` (obs, done thresholds, touch sums, Lagrangian metric), `force_scale_for_reward = 0.1` (affordance, force closure, self/table penalties) (CFG:Training; CORE:1732-1743). Raw MuJoCo force unit is Newton (inference; model is standard MuJoCo). So state-scale 1.0 = 100 N.
- Observation per slot: contact bool + impulse for object, self(obstacle) (CORE:64-68); force channels compressed by `log1p(clip(f,0,50))/log1p(50)` (OBS_FORCE_LOG1P true, CAP 50); `obj_touch_force` and `obj_ground_force` channels as well.

Definitions:
- `in_contact_k` = found and touch-gated (K/reward_terms.py:573-584). "Contact flag" = same, no force threshold beyond `touch > 1e-4`.
- `obj_touch_force` = `sum` of the object's own touch sensors x 0.01 (K/contact.py:179-201; CORE:3099-3117) - total force on the object from ALL sources, including the floor. Unit: 0.01 N.
- `obj_ground_force` (object-to-floor) = `max(0, obj_touch_force - sum_hand_slot_forces)` - a residual estimate, no dedicated sensor (K/reward_terms.py:798-801). Obs version is zeroed before LIFT_STEP (OBS_OBJ_GROUND_PRELIFT_GATED true, :817-823).
- `rest_obj_impulse` = max force of any non-taxonomy ("rest") slot on the object (:758-797), state scale.
- `hand_obj_contact_impulse` = MAX single-slot force (not the sum) among accepted hand-object slots (K/contact.py:88-104); this is what DONE_OBJ_TOUCH compares against.
- Contact ratio = (#active finger GROUPS with >= 1 active slot touching) / (#active finger groups); groups = palm + one per finger (slot_finger_id); no cos gate, no weights (:633-663). Taxonomy "active" = `finger_link_mask` (sensor space).
- Slot-set metrics (reward and eval share formulas, eps 1e-6): precision = |active & contact| / |contact|; recall = |active & contact| / |active|; F1 = 2PR/(P+R); IoU = |&|/|union|; counted per SLOT with no weights (:665-677; eval version CORE:3922-3971 uses `impulse_per_slot > 0`). Coverage = contact ratio above, via `cov = ratio^2`.
- "Force closure" is NOT a friction-cone or grasp-matrix test. It is the net wrench residual: `F = sum F_k*0.1`, `T = sum (p_k - p_obj) x F_k*0.1`, `res = sqrt(|F|^2 + |T|^2)`, `reward = exp(-0.25*res)` if any contact (K/reward_terms.py:733-743). Rewards cancelling forces / balanced contact about the object origin; ignores friction coefficient and contact normals, and it is zero-reward (not penalty) with no contact.
- "Gentle touch": penalty on the excess of total object touch force over `5*m*g*0.01 + 0.5` (state units, i.e. about 5x the object weight plus 50 N), only through the Lagrangian weight; x0.3 in lift/hold. Free-allowance weight uses the anti-gravity-adjusted weight (`obj_weight_force`, CORE:2046-2057, 2715-2717).
- Crushing: `DONE_OBJ_TOUCH = 50.0` (done reason 6) compares the max single hand-object slot force (state scale) -> 50 x 100 = about 5000 N by the stated scale, i.e. practically never reached (inference). `DONE_OBJ_TOUCH_REST = 5.0` (reason 11, rest finger presses) -> about 500 N. `DONE_OBJ_GROUND_IMPULSE = 6.0` (reason 12) -> about 600 N floor force on object. `DONE_TABLE_IMPULSE = 1e9` (off). `DONE_OBJ_VEL_Z = -15` (object-fell, from lift stage), `DONE_HAND_OBJ_DIST = 0.5` m, `DONE_HOLD_OBJ_DIST = 0.2` m (hold stage), `DONE_OBJ_Z_MIN = -0.05`, `DONE_OBJ_XY_DRIFT = 0.125` m, `DONE_WRIST_X_Z = 0.9` (CFG; K/done.py:300-407). Evaluation disables all but timeout (`timeout_only`, :419-424).
- No per-finger target force or force/pressure setpoint exists anywhere. The only force-related learning signals: gentleness (excess over a loose allowance, via lambda), force-closure residual shape, rest-finger pressing penalty/termination.

## 4. Lagrangian constraints (teacher only)

In force (CFG:handler.LAG_CONSTRAINTS) `{weight: [metric, per-step target, W_max]}`:

| weight | base W | metric | target | W_max (lambda cap = W_max - base) |
|---|---|---|---|---|
| W_TABLE_CONTACT | 1.0 | raw_table_contact_w (finger-weighted floor/forearm contact count) | 0.006 | 80 |
| W_TABLE_IMPULSE | 0.1 | raw_table_impulse_w | 0.002 | 80 |
| W_SELF_COLL | 1.0 | raw_self_contact_w | 0.03 | 25 |
| W_SELF_IMPULSE | 0.1 | raw_self_impulse_w | 0.005 | 25 |
| W_OBJ_TOUCH | 0.0 | obj_touch_force (state units 0.01 N; mean over worlds) | 2.0 (about 200 N total) | 4 |

The class default list in TEA:63-70 has 6 entries with other targets (W_OBJ_TOUCH target 0.08, W_CONTACT_NEG constraint); CFG replaces it (5 entries, W_CONTACT_NEG constant 0.5). Configs: LAG_ETA 0.05, LAG_ETA_DOWN 0.01, LAG_UPDATE_EVERY 10, LAG_WARMUP_STEPS 2e7, LAG_VIOL_CLIP 5.0, LAG_INIT_LAMBDA {} (CFG; class defaults 0.05/0.01/10/5e6/5.0).
Update rule (TEA:172-197): every iteration the metric's batch mean is EMA-smoothed (beta 0.99, `_LAG_EMA_BETA`, TEA:71, :178). Every 10th iteration, for each constraint with `cur_step >= warmup`:
`viol = clip((ema - target)/max(target,1e-8), -1, 5)`; `eta = 0.05 if viol > 0 else 0.01`; `lambda = clip(lambda + eta*viol, 0, W_max - base)`; `W = base + lambda`.
So lambda rises at most 0.25 per update and falls at most 0.01 per update (asymmetric). The metric is the rollout mean over all worlds/steps, not per-episode. Warm-up: nothing changes before 20 M budget steps.
`curriculum_pressure = mean(lambda/(W_max-base))` is fed to the critic as an extra input (OBS_CURR_PROGRESS true, TEA:124-131). Lambda is saved in the checkpoint curriculum state (TEA:199-223).
Meaning for a real controller: the learned policy minimises floor/forearm contact, self collision and total object force subject to those targets; the targets are loose in absolute terms (200 N total object touch) so the policy is NOT trained to apply minimal grip force.

## 5. Curriculum (CFG:handler)

Global: `reward_start_step = 3e7` freezes reward ramps AND the success gate until 30 M budget steps (K: rl_env_base.py:222-225, 308-309, 379-388). Budget step counter = consumed update samples (scripts/train.py:403).
- Reward-weight ramps (CFG:`reward:`; linear, progress = max(step-window progress, gate progress); rl_env_base.py:311-327): `W_OBJ_TABLE_FORCE` 0 -> 20 over 60 M..120 M; `W_MIMIC` 0.01 -> 0.1 over 40 M..120 M; `W_MIMIC_NAIVE` 0.01 -> 0.05 over 40 M..120 M. All other listed weights are `null` (no ramp).
- Success gate (CFG:`reward_gate`; rl_env_base.py:339-402): metric `success_rate_lift` (eval, lift > 5 cm at final step) >= 0.7 -> progress += 0.025 * min(1, (metric-0.7)/0.15) per eval; monotone, cap 1.0. Gate progress also speeds up anti-gravity decay and the ramps. Eval happens every 36 iterations (about 0.59 M budget steps).
- Anti-gravity assist (CORE:2651-2665, 2692-2724): upward force `alpha*m*g` on the object via `xfrc_applied`; `alpha = 0.5*(1 - p)`, `p = max(clip((step-0)/(6e7-0), 0, 1), gate_progress)` (ANTIGRAV_ALPHA 0.5, DECAY 0 .. 6e7). At the start the object feels half its weight; real gravity from 60 M steps at the latest (earlier if the gate opens, only after 30 M). The "gentle" free allowance uses `(1-alpha)*m*g`.
- Lift assist: the scripted lift. `STAGE_ACTION_JAX_MODE: true` (CFG) takes the branch in CORE:2821-2844 that returns BEFORE the decay-scaled lift: in lift stage the policy's wrist xyz is REPLACED by a scripted +z target motion `lift = max(LIFT_MIN_DIST_M 0.004, 0.004*exp(-0.25*max(0, 5-t)))` m per step (LIFT_ACTION_DIST_M 0.004, LIFT_RAMP_STEPS 5, LIFT_RAMP_RATE 0.25), applied as target integration (LIFT_TARGET_INTEGRATE true) until the OBJECT is >= 0.1 m up, then the wrist target is frozen (K/fd_vel.py:444-553). Wrist rotation is zeroed in lift and hold, finger deltas x0.5 (STAGE_FINGER_SLOW). `LIFT_DECAY_START_STEP = 1e8` / `LIFT_DECAY_END_STEP = -1` (to 150 M) are configured, but in JAX mode `lift_curriculum_scale` is never used, so the scripted lift never fades (inference from CORE:2821-2845 ordering). The policy therefore learns only fingers during lift/hold; `eval_success.py` setting `lift_curriculum_scale = 0` (scripts/eval_success.py:53-54) has no effect.
- Action-scale decay: `XYZ_SCALE_TARGET_FRAC = 1.0` -> off (CFG; CORE:2673-2690). Base scales `xyz_scale 0.015 m, rot_scale 0.03, finger_scale 0.2` per control step (CFG:rl_env).
- Wrist-slow near object: WRIST_SLOW_FACTOR 1.0 -> off.
- Retry / early success (training only): RETRY_ENABLED, RETRY_MAX 1, RETRY_APPROACH_STEPS 40, RETRY_DROP_CONTACT_STEPS 5, RETRY_MIN_LIFT_STEPS 15, RETRY_MIN_HOLD_STEPS 20; SUCCESS_EARLY_ENABLED with SUCCESS_EARLY_LIFT_HOLD_STEPS 40 or streak 70 ends the episode as success, bootstrapped like a time limit (CFG; CORE:4786-4827). Evaluation disables early success and contact-gated retry (CORE:4793, 4805).
- `SUCCESS_DONE_PROMOTION: false` (CFG): success is judged only by the eval metrics, not as an episode terminal.

## 6. PPO and the training loop

In force (CFG:training, policy):
- `nworld 2048`, `n_sub_env 30` (30 objects from `obj_idxs`, fixed list of 30 of the pool), `unroll_length 16`, `batch_size 512`, `num_minibatch 32`, `n_ppo_epochs 8`, `gamma 0.99`, `gae_lambda 0.95`, `clip_eps 0.1`, `ent_coef 1e-4`, `vf_coef 0.5`, `max_grad_norm 1.0`, `lr 1e-4` fixed (`desired_kl: null` -> adaptive LR off; lr_min/max/KL factor unused), `total_new_steps 1.5e8`, `n_evals 250`, `async_ppo true` (asymmetric critic with +20 privileged floats + curriculum pressure), seed 42.
- Update steps per iteration = `min(512*32, 2048*16) = 16384` (scripts/train.py:286-292) although 32768 control steps are simulated per iteration (inference: half of each rollout is discarded by subset sampling; this is consistent with the 4.1 h / 20 k steps/s figure in TRAIN.md: about 300 M simulated vs 150 M counted). Iterations = ceil(1.5e8/16384) = 9156; `EVAL_EVERY = 1.5e8 // 16384 // 250 = 36` iterations (about 0.59 M budget steps). One iteration = 8 epochs x 32 minibatches x 512 samples.
- Advantage normalisation: whole-rollout mean/std (grit/training/algorithm/ppo.py:130-142, 290-298). Loss: clipped surrogate, MSE value loss, tiny entropy bonus; time-limit truncation flag passed to GAE (train.py:464-466; CORE:4821-4827: success, timeout, and elapsed-time are truncations, only failure terminals are true terminals).
- Reward normalisation: `reward_norm: {enabled true, mode return, center false, clip 10, eps 1e-8, gamma null->0.99}` (grit/training/reward_normalizer.py:1-60): reward divided by running std of the discounted return, not centred, clipped to +-10 after scaling; eval/logging stay raw. TRAIN.md: "the lambda targets are tuned with it".
- Observation normalisation: `policy.obs_norm true`, clip 10; only listed terms are standardised, the rest (BPS tail etc.) pass through (CORE:3907-3920). Policy: `bps_encoder_mlp`, BPS encoder [256,128] -> 64 latent, actor MLP [256,256,128,64], critic [256]x4, layernorm, `init_std 0.35`, `min_std 0.001`, not state-dependent std, tanh-normal (CFG:policy).
- Throughput (TRAIN.md): about 20 k control steps/s on an RTX 5090, first useful lifts about 30 M steps, success > 80 % from about 90 M (Tesollo).
- Object resampling: `training.resample_objects_every` is absent from the CFG and `obj_idxs` is a fixed list with `n_sub_env = 30`, so `objects_fully_pinned` -> resampling is OFF (grit/training/resample.py:84-94). Eval objects = training objects (`eval_obj_idxs: null`, `eval_nworld: null`). The 30 training objects come from datasets GraspXL `new_training_set` + RobustDexGrasp `mixed_train` (CFG:Dataset), not literally "YCB".
- Failure bank (`grit/training/failure_bank.py`): opt-in helper that stores per-world snapshots tau steps before a failure terminal/retry and restarts later episodes from there with probability p. It is imported only by `scripts/distill.py:982`, NOT used in teacher training (grep over repo).
- Per-iteration hooks: `on_train_progress` (curriculum, Lagrangian) and, per eval, `on_eval_metrics` (gate) (scripts/train.py:403-405, 809-810).

## 7. Domain randomisation / robustness in TEACHER training

What exists (all from CFG / init code):
- Object set: 30 meshes, fixed list, uniformly assigned to 2048 worlds (CFG:`obj_idxs`, `n_sub_env`). Object spawn: upright (identity quaternion), xy offset uniform +-0.001 m (CFG:`Training.xy_offset_range`), resting on the floor with 1 mm clearance (grit/training/orchestrator/base.py:2909-2970). No object yaw, mass, scale or size randomisation found.
- Friction fixed `Training.friction: [1.2, 0.5, 0.4]` (sliding, torsional, rolling) on object geoms (CFG; grit/util/primitive_object.py:903); no range.
- Wrist start pose: sampled each reset - hand centre uniform in a box of x,y in +-0.4 m, z in 0.1..0.5 m around the object facing it, plus +-30 deg roll/pitch/yaw noise; with p = 0.2 a "palm-facing, wrist-Y-up" start at 10-25 cm height and 3-10 cm beyond the object AABB (grit/util/hand_utils.py:1738-1815; the GPU twin `warp_wrist_pose_init`, orchestrator/base.py:3054+, "matches CPU" per its docstring; inference).
- Finger start: `randomize_finger_init: true`, with `FINGER_INIT_TAX_PULL_PROB 0.6` pulling the start towards the taxonomy pose by 0.2..0.6 (CFG).
- Task randomisation: taxonomy sampled per reset (`TAXONOMY_PROB 1.0`, uniform over the hand's taxonomy table, TAXONOMY_SIZE_CONDITIONED false); target wrist frame sampled from the object cloud (generate_target_axis_and_point, +-0.2 perturbation, +-30 deg noise; hand_utils.py:1548-1572); target point noise `TARGET_PNT_NOISE_M 0.02`, dynamic noise 0.001.
- Actuator limits: the per-hand yaml `finger_gain.forcerange: 2.0` N*m (config/wuji_hand2/grit_right.yaml:43) is applied to every finger actuator at build because the run snapshot has `finger_gain.forcerange: null` (CFG; grit/util/hand_utils.py:310, 345-348). This OVERWRITES the MJCF caps (0.2-0.6 N*m for most joints, 2 for the FFJ0..LFJ0 abduction-type actuators; asset/dextrous_hand/wuji_hand2/wuji_hand2_rh_w_fore_arm_touch_contact.xml) with a uniform +-2.0, kp = 20 (inference: whether the real Wuji limit is 2.0 is not established).
- `do_domain_randomize: False` (config/wuji_hand2/grit_right.yaml:18, identical in all hand yamls): a grep of all `*.py` finds NO reader of `do_domain_randomize` (only the yaml lines) -> it is a dead flag; it controls nothing. Same for `use_obs_mask`, `do_normalize_observations` (not checked individually).
Absent in teacher training (searched `delay|latency|noise_std|mass_range|friction_range|obj_scale`): observation noise, action delay or latency, mass / friction / gain randomisation, object scale randomisation, sensor dropout, external pushes. Delay/noise/dropout DR exist only for the STUDENT (grasping_student.py:61-67, config/training/distill_teacher_to_student.yaml:44-60: `student_act_delay_prob`, `student_hist_noise_std 0.03`, `pv_pos_noise_std 0.003`, `pv_cam_noise_std 0.010`).
Hence the sim-to-real robustness of the teacher itself is not trained; the only contact-force robustness is the physics solver (impratio 5, elliptic cone `cone: 1`, `Opt.iterations 20`, CFG:Opt).

## 8. Evaluation

Protocol (`scripts/eval_success.py:33-83`, `grit/training/evaluation.py:23-259`): rebuild the env from the run's config, `--nworld 1024` (default), deterministic policy (`--stochastic` optional), ONE full episode window (MAX_EPISODE_STEPS 270 = 10.8 s) with no auto-reset (`eval_context`, timeout-only done, no early success / no done promotion, no contact-gated retry), reset RNGs pinned by `EVAL_RESET_SEED 12345` (reset draws identical; rollout not bit-reproducible, about 3.7 % worlds flip, 1 sigma about 0.17 pp). Anti-gravity is never applied in the standalone script (curriculum hooks not called), so evaluation is under real gravity (inference from CORE:2733 default 0 and absence of `set_antigrav_alpha` calls outside `on_train_progress`).
Metrics:
- `success_rate` = `success_rate_strict` = fraction of worlds with `bonus_streak >= SUCCESS_STREAK_MIN (70)` at the LAST step: the bonus condition (object lift >= 0.10 m i.e. raw_lift >= 1, one-sided, AND >= 1 touch-gated hand-object contact slot) held for the last 70 consecutive control steps = 2.8 s (evaluation.py:154-161, 200; K/done.py:479-504).
- `success_rate_lift` = object z - spawn z > `LIFT_SUCCESS_THRESH = 0.05` m at the final step, no contact requirement (CORE:3837-3849).
- `mean_return` (raw summed reward per world), `first_done_reasons` (first non-timeout done flag per world; still recorded in eval but does not terminate), `sem_contact_{iou,precision,recall,f1}`, `sem_face_angle_err_deg` at the final step (evaluation.py:172-178; CORE:3973-4000).
- Failure reason names: REASON_NAME map 1 success, 2 timeout, 3 obj_z, 4 wrist_up, 5 obj_xy, 6 hand_object_touch, 7 obj_fell, 9 hand_obj_far, 10 table_crush, 11 rest_crush, 12 obj_ground, 13 hold_far (K/done.py:252-279).
Published (README:118-125): Wuji Hand 2 = 73.0 % strict | 86.9 % lift (Shadow 93.3/95.8, Allegro 92.3/96.8, Tesollo 89.6/94.3, SH5 86.8/93.4, Inspire 82.4/89.4). Per-taxonomy / per-object breakdown: a script `scripts/eval_taxonomy.py` is referenced in CORE:3930 and `docs/gallery/wuji_hand2.md` lists 30/30 taxonomies with a successful world, but no per-taxonomy success numbers are given for Wuji in the repo docs (not searched in `scripts/` beyond the names).
Hints for Wuji being lower (nothing in code says so explicitly): reward/PPO config identical to Tesollo (diff above), so the gap comes from the hand model and its tuning: uniform actuator cap +-2.0 N*m with kp 20 applied over MJCF caps; Wuji-specific finger-group/tip weights are a late addition (comment CORE/orchestrator base.py:1496-1501, "without it they fell through to the uniform 1.0 fallback"); the hand is smaller/lighter than Tesollo (inference); strict success demands 70 contiguous steps of lifted + contact, so any slip late in the window is a failure while `lift` (final instant only) is 13.9 pp higher (86.9 vs 73.0), i.e. about 14 % of worlds lift but fail to keep it >= 10 cm with contact for the last 2.8 s (inference).

## Unknown / not found
- Real unit of the force scale (0.01) is inferred as Newton; MJCF sensor definitions (`touch` zone size) not inspected, so absolute grip forces and the "200 N" target are approximate.
- Whether `CONTACT_RATIO_SUBGROUPS` (CFG true) changes the ratio from the "palm + finger groups" description (grep for it in CORE not done; description taken from K/reward_terms.py:633-663).
- Exact GPU wrist-start kernel (`_grit_warp_wrist_pose_init_kernel`, orchestrator/base.py:217) ranges: assumed equal to the CPU `wrist_pose_init`.
- Per-taxonomy and per-object success numbers for Wuji: none stored in the repo (`scripts/eval_taxonomy.py` not opened; per-taxonomy diagnostics `_tax_stats` printed during training, CORE:4255-4348, not analysed).
- Why Wuji is lower: no explicit statement; only the circumstantial hints above.
- Joint-limit penalty, finger/wrist height, table-impulse-derivative kernels read only in docstring form.

## Differences from the paper / docs
- Reward combination: code is a product of coefficients (`ineq_coeff`) times additive sums, not `r_h*alpha_h + r_o*alpha_o - r_pen`; the gate includes contact ratio and the mimic RBF; some terms (finger, wrist-dir, mimic penalties) are added both inside and outside the gate (K/mixer.py:246-249). The docstring CORE:117-127 and ENV.md omit the contact-ratio/force-closure/semantic terms and show the bonus group multiplied by `ineq_coeff`; the code multiplies by `r_hand_process` (:316).
- Success: README says strict = "fingers on the taxonomy band and the object in the lift band"; code strict = lift >= 0.10 m (one-sided) with ANY one touch-gated contact for 70 contiguous steps (2.8 s) (evaluation.py:200, done.py:479-504). The paper's 3 s hold and 5 cm lift correspond to `LIFT_SUCCESS_THRESH` (5 cm, the "lift" metric, no hold) and about 2.8 s streak. `SUCCESS_STREAK_MIN` default text in evaluation.py mentions 80 / 30.
- Taxonomy "mimic" has NO tolerance in joint space around the template for active fingers beyond relu with 0.6 rad dead zone (0.2 rad rest); the "force" part of the paper's observation/rewards is replaced by force-closure residual + gentleness via Lagrangian.
- `do_domain_randomize: False` is not wired to anything; README/paper imply no DR for the teacher - consistent, but the flag looks like a switch and is not one.
- The lift curriculum (decay of scripted wrist lift) described in CORE:2627-2650 and ENV.md ("curriculum: lift assist decay") is inactive under STAGE_ACTION_JAX_MODE: true; the wrist lift stays scripted for the whole of training and evaluation. Object count: config uses 30 GraspXL/RobustDexGrasp objects, not the paper's YCB.
- 150 M "steps" in README/TRAIN.md count consumed update samples; simulated control steps are about 2x (inference, section 6).
- Eval objects = training objects (no held-out set), so published numbers are in-distribution.

## Implications for a real pick-carry-place controller
- The learned policy does NOT regulate grip force toward a setpoint: no force target exists; only a loose cap (about 5x weight + 50 N free, 200 N total target via lambda) and a done threshold that is practically unreachable (about 5000 N). A real controller must own force regulation: estimate required grip force (weight/friction), servo to it with margin, and monitor slip (the sim object-velocity-relative term `exp(-0.5*|v_rel|^2)` is the only slip proxy).
- "Enough force" in training = holding the object >= 10 cm with >= 1 contact for 2.8 s; with 1 touch-gated slot counted as success. A real stack needs a stricter success/hold check (multi-contact, force above slip threshold, closed-loop object pose).
- "Right fingers" IS learned: taxonomy-active vs rest slot rewards (recall/precision/F1/IoU, contact-neg penalty, rest-crush done at about 500 N). The real controller can keep this by commanding the taxonomy finger mask and reading per-finger contact; it should monitor rest-finger contact and extra contact on palm/forearm.
- Lift and hold wrist motion is scripted (rule-based +z, 4 mm/step ramp, rotation frozen, finger deltas x0.5). A real pipeline must reproduce this carry/lift scheduler (including "stop when object reaches 10 cm, then freeze target") and add the carry (xy transport) and place phases, which are not trained at all; place/release and put-down have no reward or term here.
- Floor/forearm contact avoidance is enforced by lambda up to 80x weight and the 0.2 discount when most fingers wrap; a real arm needs its own clearance/compliance and cannot rely on this (the training "table" is a floor with no support-surface compliance).
- Teacher training had no sensor noise, delay, mass/friction/gain randomisation or object-scale variation (only start pose, finger init, taxonomy, target noise; xy +-1 mm); every sim-to-real robustness measure (latency, noise, friction margin, torque limits +-2 N*m uniform vs real) has to be added or handled outside the policy; the student adds act-delay/history noise DR.
- The reward depends on privileged contact impulses (touch sensors with 10-float packets: force, position, normal per link). A real hand with tactile sensing would need an equivalent per-link contact flag + normal force; without them, the contact terms (contact ratio, rest penalty, gentle penalty, force closure) cannot be reproduced and the student's masking approach applies.
- Evaluation numbers (73 % strict for Wuji) are in-distribution, on training objects, under 25 Hz control, deterministic policy, with a scripted lift; expect lower on real objects; plan retry/regrasp (sim retry max 1, 40 approach steps, drop detection after 5 contactless steps) as part of the controller.
- Anti-gravity and reward-gate curricula are training aids only; nothing from them transfers, but the final policy is trained under real gravity for 90 M of 150 M steps (anti-gravity ends by 60 M).
