# C - Observation, shape feature, networks, student constraints, distillation, deployment contract (GRIT code)

REPO = `code/ex/Learning Dexterous Grasping from Sparse Taxonomy Guidance/Grasping_with_Sparse_Taxonomy-main`.
All paths below are relative to REPO. Read-only analysis; nothing was run. "(inference)" = my reading, not stated in the code.
"Config in force" = `pretrained/wuji_hand2_grasping_teacher/config.yaml` (teacher) + `config/training/distill_teacher_to_student.yaml` `student.training_overrides` (student). No Wuji student checkpoint or Wuji distill config exists; the distill yaml targets the Tesollo teacher (`distill_teacher_to_student.yaml:25-31`) and must be re-pointed with `--overrides teacher.hand=wuji_hand2 teacher.save_dir=pretrained/wuji_hand2_grasping_teacher` (`:5-6` shows the pattern).

Wuji counts (right-hand info; the left hand is a Y-mirror of it, `grit/util/hand_info/wuji_hand2/lh_info.py:1-24`):
- n_ctrl = 20 (`rh_info.py:87,91`; joint order thumb[cmc_flex,cmc_abd,mcp,ip], then index/middle/ring/pinky [mcp_flex, mcp_abd, pip, dip], `rh_info.py:15-20`).
- n_sensors (= n_sites, sensor space) = 17: palm, forearm, then (proximal_abd, middle, distal) x 5 fingers (`rh_info.py:68-77`, forearm index = 1 `:86`). Derived from the sensor list; the code reads `len(env.hand_sensor_site_id_list)` (`grit/training/rl_envs/grasping_core.py:1272`). (inference: 17 = 2 + 15)
- n_slots (= n_obj_contact, contact slots) = 16: palm + 15 finger-link bodies, no forearm (`rh_info.py:79-81`; `grasping_core.py:83-88` in the docstring, count rule `:1127-1135`). (inference: 16)
- action_dim = 3 + 6 + n_ctrl = 29 (`grit/util/warp_action.py:584-594`).
- Control step: `ctrl_dt 0.04`, `sim_dt 0.005`, `sim_nstep 8` (config.yaml:125-126, 375) = 25 Hz.

## 1. Actor observation layout for Wuji

Order = layout (`grasping_core.py:2887-2910` for the term list, `:2920-3026` for the kernel launches; `ENV.md` table matches). Offsets computed by me from the widths. Core width formula `_core_obs_dim` `grasping_core.py:1094-1125`.

| # | term | width (Wuji) | cols | definition / frame / unit | sim source |
|---|---|---|---|---|---|
| 1 | site_pcd_err | 3*(ns-1)=48 | 0-48 | per site (forearm excluded): `R_wrist^T * (nearest_object_surface_point - site_pos)`; wrist frame, metres, no clip, not normalised by the kernel. Nearest = nearest of the 1024 object surface samples (full, not partial) (`kernels/fd_vel.py:191-214`) | `best_pt` from the reward pipeline's PCD scan, `d.site_xpos`, `d.xmat` |
| 2 | hand_center_pcd_err | 3 | 48-51 | same, origin = hand centre (`hc_p = R_wrist*offset + wrist_p`) (`fd_vel.py:218-240`) | `best_pt_hc` |
| 3 | rot6d | 6 | 51-57 | world-frame x and y axes of hand-centre rotation MINUS the first two rows of the frozen `target_R` (`fd_vel.py:244-268`; the target-only 6 extra channels are commented out) | `d.xmat`, `cond.target_R` |
| 4 | site_z_above_table | ns=17 | 57-74 | `site_z_world - table_height` for each of the 17 sites (`fd_vel.py:272-284`); `table_height` = `sampled_env.table_height` or 0 (`grasping_core.py:2944`); config has `with_table:false`, `table_height:0.6` (config.yaml:8-9) so the effective value is not established here | `d.site_xpos` |
| 5 | obj_pose_diff | 6 | 74-80 | `obj_p_init - obj_p` (world xyz) + rpy of `R_init^T R_obj` (`fd_vel.py:288-311`) | `d.xpos`, `d.xmat` of object |
| 6 | joint_qpos | n_ctrl=20 | 80-100 | raw joint angle (rad) at ctrl-addressed joints (`obs.py:17-31`) | `d.qpos` |
| 7 | qpos_tax_err | 20 | 100-120 | `target_qpos - qpos`, set to 0 where `abs(err) < 0.1` (OBS_TAX_ERR_DEADZONE 0.1 in force, config.yaml:247; raw error otherwise) (`obs.py:35-59`) | `cond.target_qpos` (taxonomy template) |
| 8 | finger_link_mask | ns=17 | 120-137 | taxonomy active(1)/rest(0) in sensor space; forearm slot always 0 (`obs.py:93-102`, `grasping_core.py:1266-1277`) | `cond.specific_finger_link_mask` |
| 9 | per_slot_contact | 4*16=64 | 137-201 | obj_bool(16) \| obj_impulse(16) \| obstacle_bool(16) \| obstacle_impulse(16); bool = impulse>0; impulses = `log1p(clip(f,0,CAP))/log1p(CAP)` in [0,1] (OBS_FORCE_LOG1P true, CAP 50, config.yaml:249-250); obstacle = self-collision OR table (`obs.py:106-135`) | reward-pipeline per-slot impulse buffers, force-scaled (`force_scale_for_state 0.01`, config.yaml:26) |
| 10 | obj_touch_force | 1 | 201-202 | summed object touch force, same log1p/[0,1] compression (`obs.py:139-149`) | object touch sensors |
| 11 | obj_ground_force | 1 | 202-203 | approx object-floor force, same compression; forced to 0 before LIFT_STEP when OBS_OBJ_GROUND_PRELIFT_GATED (true, config.yaml:248) (`reward_terms.py:805`, call `grasping_core.py:2985-2988`) | sim |
| 12 | torque_proxy | 20 | 203-223 | `ctrl_target - qpos`, signed log1p `sign(e)*log(1+abs(e))` (OBS_TORQUE_PROXY_LOG1P true, config.yaml:251) (`obs.py:63-89`) | `d.ctrl`, `d.qpos` |
| 13 | fd_vel | 12 | 223-235 | see section 3 | pose snapshots |
| 14 | proj_gravity | 3 | 235-238 | `R_wrist^T * (0,0,-1)` (`reward_terms.py:827`) | `d.xmat` |
| 15 | lift_target_vec | 3 | 238-241 | `R_wrist^T * (obj_spawn + (0,0,LIFT_TARGET_M=0.1) - p_obj)`, always on (`reward_terms.py:846`; docstring `grasping_core.py:78`) | object pose |
| 16 | ep_stage | 4 | 241-245 | `ep_step/T1` (T1 = HOLD_STEP + SUCCESS_EARLY_LIFT_HOLD_STEPS = 140+40 = 180, clamped to [0,1], `grasping_core.py:4730-4743`, `retry.py:188-201`) + one-hot of the TICK-based stage (0: step<90, 1: 90..139, 2: >=140) (`fd_vel.py:314-347`) | `ep_step` counter |
| 17 | student_hist | K*(2*20+29) = 207 (K=3) | 245-452 | student only, see section 4 | |
| 18 | bps_feature / partial_bps_feature | 1024 | 452-1476 (student) or 245-1269 (teacher) | see section 2 | |

Totals for Wuji (arithmetic mine, verified two ways against `_core_obs_dim`):
- Core = 245. Teacher actor obs_dim = 245 + 1024 = **1269** (`grasping_core.py:4626-4628`).
- Student obs_dim = 245 + 207 + 1024 = **1476** (K=3 incl. action; with `student_hist_k` = 0 it would be 1269).
- Teacher critic obs = actor obs + 20 privileged + 1 curriculum-pressure scalar (OBS_CURR_PROGRESS true, config.yaml:328) = **1290** (`grasping_teacher.py:75-77`).
- Student hybrid-RL critic obs = teacher obs without history (1269) + 12 cvel-based wrist/object velocities = **1281** (`grasping_student.py:598-612`).
- Obs normaliser standardises only: site_pcd_err, hand_center_pcd_err, site_z_above_table, obj_pose_diff, joint_qpos, qpos_tax_err, fd_vel; everything else (contact, torque_proxy, rot6d, masks, ep_stage, gravity, lift_target_vec, history, BPS) passes through raw (`grasping_core.py:834-837, 3907-3920`).

Action layout (not in ENV.md accurately): `[wrist dxyz (3, wrist-local) | wrist rot 6D residual around identity (6) | finger delta (20)]`, scaled by `xyz_scale 0.015 m`, `rot_scale 0.03`, `finger_scale 0.2 rad` per control step (config.yaml:376-378; `warp_action.py:584-594`). Policy output = `tanh(.)` in [-1,1].

## 2. Shape feature (BPS)

- Basis-point file `data/bps_basis_points.npz`, key `bps_data`, dtype float64, shape (1024, 3) (header read with a 6-line stdlib script). Value ranges (computed by me): x in [-0.0495, 0.1999], y in [-0.1500, 0.1498], z in [-0.1500, 0.1495] metres, i.e. a 0.25 x 0.30 x 0.30 m box, offset toward +x. Loaded at `grasping_core.py:4648-4665` (random fallback `uniform(-0.075,0.15)` if the file is missing). `n_bps 1024` (config.yaml:24).
- Frame: **hand-centre local**. `bp_world = (R_wrist * R_hc) * b + (R_wrist * t_hc + wrist_p)` with `rh_hand_center` 4x4 (`bps_critic.py:55-58`, `student_view.py:53-58`). For the right Wuji hand `t_hc = (0.02541, 0.00124, 0.075)`, `R_hc` is a ~15.7 deg rotation about Y (`rh_info.py:46-49`); the code itself marks this as PROVISIONAL (`rh_info.py:28-31`). The left hand keeps the rotation and flips the Y translation, also "provisional" (`lh_info.py:8-9`). Whether the left BPS is mirrored in b is not done: the same file is used (inference).
- Feature: `feat_b = exp(-gamma * min_k ||P_k - bp_world_b||)`, gamma = 25 (`bps_critic.py:62-65`; class attr `BPS_GAMMA 25.0` `grasping_core.py:4620` is what the kernel launch uses, `:4725`; config `bps_gamma 25.0` config.yaml:25 is only stored as `self.bps_gamma` `:4663`). No distance clipping; 0 if `n_pts == 0`. Value is 1 at the surface, 0.37 at 4 cm, 0.02 at 15 cm.
- Below-support mask: a basis point whose world z < table_height gets 0 (`bps_critic.py:51-53`, `grasping_core.py:4665`).
- Object surface points: `build_variant_pcd_cache(n_sample=1024)` (`grit/training/orchestrator/base.py:887`; also `:810`) - area-weighted random samples of the object mesh (`base.py:2883-2887`), stored body-local per variant, transformed to the world frame every step (`grasping_core.py:3040-3095`). **1024 points**; `Training.n_pcd: 2048` (config.yaml:13) is not read by any code I found (grep: only `base.py:4145 n_pcd_subsample`). The same 1024 points feed site_pcd_err and the teacher BPS.
- Teacher: full, live (re-evaluated every step against the true object pose) BPS (`grasping_core.py:4711-4713`).
- Student partial view (`grit/util/warp_partial_view.py`, `grasping_student.py:41-47, 236-257, 508-543`):
  - Hidden-point removal: Katz spherical flipping on a spherical depth grid `grid_res = 120` (class default `PV_GRID_RES 120`; no yaml override), `radius_scale 100`, `tol_scale 1e-3`, 4-neighbour dilation (`warp_partial_view.py:1-63, 159-192, 326-328`). A point is visible if its flipped norm >= local max - tol. Invisible points are excluded from the nearest-point scan (`student_view.py:41-47`); if nothing is visible the feature is 0.
  - Camera: one of 2 boxes x in [0.6,1.4], y = +0.5 or -0.5, z in [0.4,0.8] (`DEFAULT_CAM_BOXES`, `warp_partial_view.py:336-339`); a random point in the box is only used for its DIRECTION from the object root-body position; camera placed `cam_dist = 0.30 m` from the object centre in that direction (`:196-239`; `PV_CAM_DIST 0.30`). World frame, so the camera is always on the +x side, high, left or right of the object (the world axes, not hand axes).
  - Noise (config in force, `distill_teacher_to_student.yaml:42-46`): `pv_freeze_initial_view: true`, `pv_pos_noise_std 0.003` (Gaussian per coordinate per point, m), `pv_dropout_prob 0.05` (per point), `pv_cam_noise_std 0.010` (Gaussian on camera position, m). Class defaults are 0.0 for all three (`grasping_student.py:65-67`).
  - Frozen at episode start: `capture_masked` copies the true world-frame PCD of the reset worlds into `frozen_pcd` once, adds the point jitter and drop-out mask there; camera is resampled at the same time; thereafter `refresh_from_frozen()` recomputes visibility from the frozen cloud every step (`warp_partial_view.py:519-563`, `grasping_student.py:361-366, 514-532`). The frozen cloud is a **world-frame snapshot**: it does not move with the object, and it is not re-captured after a retry (retry only rewinds the clock/stage). The BPS feature still changes every step because the basis points ride with the hand.
  - The feature is evaluated every step, but zeroed (blind) while the obs-stage >= 1 (section 4).

## 3. fd_vel (12 channels)

`_fd_vel_update_kernel` `kernels/fd_vel.py:21-82`, copied into obs by `_obs_fd_vel_kernel` `:111-119`; docstring says it replaces `d.cvel` so that the signal is "reproducible from pose history alone at deployment" (`fd_vel.py:11-17`).
- One control step finite difference: `dt = sim_nstep * opt.timestep = 8 * 0.005 = 0.04 s` (`grasping_core.py:2060-2061`; `timestep = overall_cfg.sim_dt`, `orchestrator/base.py:861`). No filtering, no multi-step average. Clip per component `FD_VEL_CLIP = 10.0` (m/s, rad/s) (`grasping_core.py:808`; not overridden in config.yaml).
- Frame: the **previous** control step's wrist frame (`R_w_prev^T`), SI units.
  - [0:3] wrist lin = `R_prev^T (p_w - p_w_prev)/dt`
  - [3:6] wrist ang = `rotvec(R_prev^T R_w)/dt`
  - [6:9] object lin (relative) = `R_prev^T (p_o - p_o_prev)/dt - wrist_lin`
  - [9:12] object ang (relative) = `R_prev^T (R_o_prev * rotvec(R_o_prev^T R_o))/dt - wrist_ang`
- Reset: first step after a reset writes zeros and only seeds the previous pose (`fd_valid`, `fd_vel.py:54-58, 85-107`) so the teleport never appears as a spike.
- Student: channels 6-11 (object) are zeroed for the whole episode (`student_blind_fd_vel_obj true`, `grasping_student.py:626-628, 710-711`); only the wrist 6 remain.

## 4. Student masking and history

Flags in the distillation config (`distill_teacher_to_student.yaml:38-61`) and effect (all in `grasping_student.py`; masking order in `_student_post_obs` `:408-577` then `_blind_post_obs` `:694-713`):

| key | value | effect |
|---|---|---|
| student_drop_contact | true | zeroes cols per_slot_contact + obj_touch_force (65 cols) (`:508-513`, range `:228-234`) |
| student_drop_ep_step | true | zeroes ONLY the ep_step_norm slot (1 col, `:503-507`) |
| student_drop_obj_ground_force | true | zeroes obj_ground_force (`:712-713`) |
| pv_freeze_initial_view | true | frozen partial view (section 2) |
| student_stage_from_obs | true | obs-driven stage machine; writes a scalar 0/1/2 into col ep_stage+1 (`:310-334, 457-476`; `student_view.py:409-474`) |
| stage_lift_frac | 1.0 | stage 1->2 threshold = 1.0 * LIFT_TARGET_M = 0.10 m |
| stage_hc_dist_m / stage_near_ticks | NOT in the yaml; class defaults 0.06 m / 5 (`:48-49`), overwritten by `stage_autocal` and written into the snapshot (`distill.py:586-605`, DISTILL.md "Snapshot keys") |
| student_tracking_free | false | the "frozen/dropped pcd_err" mode is off (`:266-279`) |
| student_track_approach_only | true | in stage 0 live pcd_err/obj_pose_diff are cached, in stage >= 1 the cache is written back (`student_view.py:169-186`) - but see the surprise below |
| student_track_rigid_attach | false | |
| student_blind_after_grasp | true | zero BLIND_TERMS (`site_pcd_err`, `hand_center_pcd_err`, `lift_target_vec`, `bps_feature`=the partial BPS) when the gate says "blind" (`:26-27, 701-707`) |
| student_blind_fd_vel_obj | true | see section 3 |
| student_blind_near_m | 0.0 | gate = obs-stage >= 1 (`keep = stage < 1`, `:705-706`); class default would be 0.03 m latch (`:73`) |
| ALWAYS_BLIND_TERMS | (code constant) | obj_pose_diff (6 cols) zeroed for the whole episode (`:29, 710-711`) |

Obs-driven stage machine (`student_view.py:409-474`, wired `grasping_student.py:457-476`): stage 0->1 when `best_dist_hc` (hand-centre to nearest object surface point, from the TRUE live object PCD) < `dist_thresh` for `near_ticks` consecutive ticks (touch gate off by default, `:51-52`); stage 1->2 when the **wrist z** has risen more than `stage_lift_frac*0.1 m` above the wrist z recorded at the 0->1 transition (wrist-z proxy is used because `approach_only` is on, `:459`); monotone within an episode; rewound to 0 by a ground-truth retry or by the re-grasp head (section 6). `stage_autocal` fits `dist`, `near_ticks` and the wrist-z threshold by grid search against the teacher's ground-truth contact/lift times (`distill.py:196-312`, grids `[0.02..0.12]`, `[1,2,3,5,7,10]`, `[0.03..0.15]`); GT is used only at calibration.

Order of operations for the blind terms: the freeze copy (student_view.py:169-186) happens first, then `_blind_post_obs` multiplies the same columns by `keep = 0` at stage >= 1, so at stage >= 1 site_pcd_err, hand_center_pcd_err, lift_target_vec and the BPS tail are exactly **zero**, not "frozen" (inference from ordering: `grasping_student.py:142-144` calls `super()._collect_obs_kernel()` before `_blind_post_obs`). After a rewind to stage 0 they become live again.

**Surprise - tick-clock leak (inference):** the ep_stage block is `[ep_step_norm, onehot(stage0), onehot(stage1), onehot(stage2)]` (4 cols). The student stage kernel writes its scalar into `ep_stage_col + 1` (`grasping_student.py:313`, comment still says "[ep_step_norm, stage]"), i.e. it overwrites the tick one-hot[0] with 0/1/2, while `student_drop_ep_step` zeroes only col +0. Cols +2 and +3 keep the teacher's TICK-based one-hot (step>=90 / step>=140, rewound on retry). So the student actor still receives two clock-derived flags. Stage layout predates the one-hot change. I found no other code masking them (`grep ep_stage` in grasping_student.py / distill.py only shows lines 263, 313, 468).

History (`grasping_student.py:178-226`, kernel `student_view.py:274-318`):
- K = `student_hist_k` = **3** in the config in force (paper: 10; the yaml comment says "3-step history" `distill_teacher_to_student.yaml:18`). `student_hist_lags` unset -> consecutive frames (multi-scale lag variant exists, `:181-184`, `student_view.py:340-381`, not used).
- Frame content = `[joint_qpos (20), torque_proxy (20), last COMMANDED action (29)]` = 69 floats (`student_hist_include_act true`), frame 0 = current values (+noise), frames 1..K-1 = shifted past; block width 207. It is stored after the rest of the obs is complete, between the core and the BPS tail (`obs_term_layout` `:82-96`). Cleared at episode reset (`:342-352`).
- The action recorded is the policy output before the delay randomisation (`step()` `:160-173`). Real-robot meaning: the policy's own previous command, in [-1,1].
- Randomisation: per control tick the whole history update is skipped with prob `student_hist_skip_prob 0.35` (per world, one decision for all columns, `student_view.py:301-305`); Gaussian noise std `student_hist_noise_std 0.03` on each recorded value (also on the action columns; not on the current core joint_qpos/torque_proxy); `student_act_delay_prob 0.25`: with this probability the env applies the previous tick's command instead of the new one (1-tick action delay, `:164-173`). DR ramp: linear 0 -> full over the first `dr_ramp_frac 0.3` of DAgger iterations, then full for later RL/eval (`distill.py:572-584, 740-741, 924`).
- Does the actor see the history? Default **yes**: `student.actor_drop_hist` defaults false and the yaml does not set it (`distill.py:511`). With it true the actor gets 1269 inputs and history feeds only the re-grasp head (`distill.py:504-520`). yaml comment says history is "input to the re-grasp regressor" only; the code feeds the actor too.

## 5. Networks

- Registered policies (`grit/model/*.py`): `normal_tanh_mlp` (`base_networks.py:81`), `per_finger_mlp` (`:492`), `bps_encoder_mlp` (`bps_networks.py:110`), `shared_single_mlp` (`shared_single.py:34`), `shared_cross_embodiment_mlp` (`shared_cross_embodiment.py:51`). In force for Wuji teacher AND distilled student: `policy.name: bps_encoder_mlp` (config.yaml:386; `Training.network_type: normal_tanh_mlp` at :30 is a stale field).
- `bps_encoder_mlp` config in force (config.yaml:386-408): `bps_dim 1024`, `bps_encoder_dim [256,128]`, `bps_latent_dim 64`, `hidden_dim [256,256,128,64]`, `critic_hidden_dim [256,256,256,256]`, `min_std 0.001`, `var_scale 0.25`, `use_layernorm true`, `obs_norm true`, `obs_norm_clip 10.0`, `state_dependent_std false`, `init_std 0.35`.
- Actor forward (`bps_networks.py:62-107`): `base = obs[:, :D-1024]`, `bps = obs[:, D-1024:]`; `z = enc(bps)` with enc = Linear(1024,256)-LN-ReLU-Linear(256,128)-LN-ReLU-Linear(128,64)-ReLU; trunk over `[base | z]`: Linear-LayerNorm-ReLU x4 (256,256,128,64) (`base_networks.py:265-285`); head Linear(64, 29). The BPS tail must be the LAST 1024 columns. The obs normaliser runs on the full obs before the split.
- Action distribution: Gaussian in pre-tanh space, then `tanh` (squashed Gaussian, log-prob with tanh Jacobian `base_networks.py:323-334`). State-INDEPENDENT std: one learned vector `std_param` (29), `scale = (softplus(std_param) + min_std) * var_scale` (`:288-307`); initial from `init_std 0.35`. Deterministic inference: `tanh(loc)` (`forward`, `:337-345`); `act(..., deterministic=True)` uses `pre_tanh = loc`. Phase-gated std exists but is not set in config.
- Critic (teacher, asymmetric): separate plain MLP (no BPS split) over 1290-d critic obs, 4x[Linear-LN-ReLU] 256 wide, Linear(256,1); it has its own normaliser; the 20 privileged floats (`bps_critic.py:69-126`): [0:6] object x/y world-axis columns (rot 6D), [6:12] object linear+angular velocity relative to wrist in wrist coords, [12:15] target point minus hand centre (world), [15:18] gravity in wrist frame, [18] object lift height, [19] LIFT_TARGET_M minus lift; +1 curriculum-pressure scalar (`grasping_teacher.py:100-117`). Privileged GT block is standardised, pressure scalar raw (`:83-88`).
- Student critic in hybrid RL: same plain-MLP critic over 1281 dims (`distill.py:493-495, 530-532`); in the saved snapshot `async_ppo` is set false and `critic_obs_dim` recorded (`:1218-1220`).
- Obs normaliser (`obs_normalizer.py`): `clip((x-mean)/sqrt(var+1e-8), -10, 10)` per dimension, float64 running mean/var/count (parallel Welford), updated only in train-mode `act()`; passthrough mask buffer stored in the checkpoint. Stats travel in `state_dict`. Quirk: in DAgger `student.act(...)` is called in train mode on replay minibatches, so statistics are also updated by buffer samples (`distill.py:768, 796-802`) (inference).
- Parameter counts: not stated in the code. My arithmetic: teacher actor ~0.49 M (BPS encoder 304,320 + trunk 187,712 + head 1,885 + std 29 = 493,946); student actor (trunk input 452+64) ~0.55 M (546,938); teacher critic ~0.53 M (530,177); re-grasp head 96,513; object-pose aux head 9,094. (inference: hand arithmetic, no run)

## 6. Distillation (`scripts/distill.py`, config `distill_teacher_to_student.yaml`)

Setup: student env = teacher snapshot with `env_name := grasping_student`, `student.training_overrides` injected into `cfg.Training`, `nworld 2048`, 30 objects (`distill.py:379-392`). Warm start: copies teacher tensors whose shapes match (`:534-538`; the first trunk layer, std_param and normalisers differ in shape or are partly shared; the BPS encoder and later layers carry over). `stage_autocal` runs first with DR off (`:586-605`). `lift_curriculum_scale` pinned to 0 (`:405-406`).

DAgger loop (`:726-885`), `n_iters 4000`:
- One env step per iteration over all 2048 worlds. Per-episode driver mode per world: 0 = teacher drives, 1 = student drives (stochastic sample), 2 = blend (each step a coin flip teacher/student). `beta` linear from `beta_start 0.7` to `beta_end 0.1`; on episode reset P(teacher) = `beta*(1-p_blend)`, P(blend) = `p_blend 0.2`, rest student (`:728-731, 739, 813-819`).
- Teacher labels: `teacher.act(teacher_obs, deterministic=True)` where `teacher_obs = collect_teacher_obs()` = unmasked core + full live BPS, no history (`grasping_student.py:579-596`); stored pairs (student_obs, teacher_loc, teacher_scale) in a GPU ring buffer of `buffer_cap 400000` (`:99-126, 746`). The state distribution is the one visited by the mixed driver, the labels always come from the teacher on privileged obs.
- Per iteration `grad_steps_per_iter 4` Adam steps, `batch_size 4096`, `lr 3e-4` with KL-adaptive lr (`desired_kl 0.02`, range [1e-6, 1e-3], factor 1.5), grad-clip 1.0 (`:766-792`).
- Loss (`distill_loss`, `loss: mse+kl`, `:718-724`): `MSE(student_loc, teacher_loc)` (pre-tanh means) + `KL(N(teacher_loc, teacher_scale) || N(student_loc, student_scale))` summed over actions, mean over batch; both with coefficient 1 (no weights). Plus `aux_objpd_coef 2.0 * aux_loss` and `aux_regrasp_coef 1.0 * BCE`.
- Object-pose aux head: input = actor trunk output (64-d feature), MLP 64-128(ReLU)-6; target = teacher-obs `obj_pose_diff` (true value, 6 floats, the student sees zeros there); MSE; used as representation shaping, "removed at deployment" (`:612-638`, stated `:615`). `aux_terms` default `obj_pose_diff`.
- Re-grasp head (`:640-676`, `RegraspPredActor` `:155-179`): inputs = columns of `joint_qpos`, `torque_proxy`, `student_hist` of the STUDENT obs = 20+20+207 = 247 floats for Wuji (`regrasp_input_terms`); MLP 247-256-ReLU-128-ReLU-1; BCE with logits, `pos_weight 3.0`; label = `regrasp_label` computed by the env: `((stage >= 1) & ~contact) | ((stage >= 2) & (lift_z < LIFT_SUCCESS_THRESH 0.05))`, stage = obs-driven stage, contact = true hand-object contact, lift_z = true object rise (`grasping_student.py:694-700`; LIFT_SUCCESS_THRESH 0.05, config.yaml:320). Decision: `sigmoid(logit) > 0.5`; the stage is rewound to 0 (and near-counter cleared) after `REGRASP_PRED_CONSEC = 10` consecutive positives and only if stage >= 1 (`:373-384`; 10 ticks = 0.4 s at 25 Hz). During training the rewind source is `gt` (`REGRASP_STAGE_RESET_SOURCE: gt`, `regrasp_train_source: gt`, yaml:100, 127); evaluation in deployment mode uses `pred` (`distill.py:904-916`). The head is independent of the trunk and is saved separately.
- Evaluation: `run_eval` for teacher / student / student with predicted re-grasp, with full DR (`:887-925`). DISTILL.md reports on another hand: teacher 0.866 strict, DAgger 0.850, DAgger+RL 0.863 (docs, not reproduced here, Mimic hand).

Hybrid RL fine-tune (`rl_finetune`, `:927-1214`), `iters 600` (+ `critic_warmup_iters 30` vf-only first), `rollout_len 64`, `ppo_epochs 4`, `minibatch 8192`, `clip 0.2`, `gamma 0.99`, `gae_lambda 0.95`, `vf_coef 0.5`, `ent_coef 0`, `lr 1e-4` (adaptive, desired_kl 0.02), reward norm OFF:
- Loss = PPO clip + `vf_coef*value loss` + `bc_coef * KL(teacher || student)` + `aux_objpd_coef * aux`; `bc_coef` linear from `bc_kl_start 1.0` to `bc_kl_end 0.15` over the iterations after warm-up (`:1127-1131, 1165-1174`). Teacher distribution recomputed on the same states (`:1047-1048`). Critic asymmetric (`critic: asym`).
- Re-grasp head frozen (`freeze_regrasp_head true`); student env uses reward overrides (success-streak bonus 1.0*0.05, table penalties 5, W_REGRASP_BONUS 1.0, etc., yaml:64-98).

Saved (`:1216-1245`): `output/checkpoints/<hand>_grasping_student_<run_tag>/` (DAgger snapshot) and `..._rl/` (post hybrid RL): policy `.pt` (actor input dim `ACTOR_DIM`), `config.yaml` with `critic_obs_dim`, `regrasp_head.pt` = `{state_dict, input_cols, input_terms, consec 10, threshold 0.5, env_name, obs_dim}`. The snapshot must carry `stage_hc_dist_m`, `stage_near_ticks`, `stage_lift_frac`, `student_blind_near_m` (DISTILL.md last section; written `distill.py:596-602`).

## 7. Deployment contract (what a real robot must supply every control step for the STUDENT actor)

No inference or export code exists. `grep -rIn "onnx|torchscript|jit.trace|rclpy|ros2|.export("` over the repository (.py, .md, .yaml) returns nothing. The only inference path is `scripts/evaluate.py` / `eval_success.py` / `ObsSwapActor` inside the simulator (`distill.py:129-179`), and `policy.forward(obs)` = `tanh(loc)` (`base_networks.py:337-345`) is the only deployable function.

Per control tick (25 Hz in training; 0.04 s), Wuji left hand, student obs width 1476 (or 1269 with `actor_drop_hist`):

| signal | needed? | how produced |
|---|---|---|
| joint_qpos (20) | always | encoders |
| torque_proxy (20) | always | `ctrl_target - qpos`, signed log1p; needs the actual commanded joint target of the previous/current tick (setpoint after clamping) |
| qpos_tax_err (20), finger_link_mask (17) | always | grasp command: taxonomy template and engagement mask (from planner), deadzone 0.1 rad applied |
| rot6d (6) | always | hand-centre x,y world axes (from arm+wrist FK) minus rows 0,1 of the command `target_R` (sampled in sim as a noisy copy of the initial wrist orientation, `target_sampling.py:32-36`) |
| proj_gravity (3), site_z_above_table (17) | always | wrist orientation and 17 site heights from FK, support-plane height (known) |
| fd_vel wrist (6) | always | wrist pose at t and t-1 (arm FK), frame of previous wrist, dt = 0.04 s, clip 10 |
| ep_stage (4) | always | col 0 = 0 (masked); col 1 = obs-driven stage (0/1/2, state machine in the controller); cols 2,3 = TICK-based one-hots (step>=90, step>=140; ep_step rewound on retry) - see the clock-leak surprise in section 4 |
| history (207) | always (unless `actor_drop_hist`); for the head always | last 3 frames of [qpos, torque_proxy, last action] with the same skip/noise statistics |
| site_pcd_err (48), hand_center_pcd_err (3), lift_target_vec (3) | **stage 0 only** (zero at stage >= 1) | requires live object pose AND the complete object surface model (nearest point of the 1024 full-surface samples, including sides never seen by the camera) at every tick of the approach; `lift_target_vec` also needs the stored spawn position |
| partial BPS (1024) | **stage 0 only** (zero at stage >= 1) | one depth frame at episode start (camera ~0.3 m from the object, noise/dropout as in section 2) -> point cloud transformed to the world/base frame once, HPR-filtered visibility; each tick `exp(-25*d)` between 1024 hand-centre-local basis points (moved with the hand) and the VISIBLE frozen points; points below the table plane -> 0; stale if the object moves |
| stage machine input | stage 0 | `best_dist_hc` = distance hand centre to nearest object surface point (needs object pose in the approach), then wrist-z rise for 1->2 |
| contact (65), obj_ground_force, obj_pose_diff (6), fd_vel object (6) | **never** (zeros) | |

- Object pose tracking is therefore needed from the start until the stage machine reaches 1 (hand centre within `stage_hc_dist` ~0.06 m for ~5 ticks, values fitted by autocal), and again after any re-grasp rewind. During lift/hold no object information is needed; the loss of the object is inferred by the re-grasp head from joint/torque/history.
- Depth camera / point cloud: only once per episode (frozen frame); not re-captured after a rewind in this code.
- Policy output: 29 floats in [-1,1]: wrist-local dxyz (x0.015 m), 6D residual rotation (x0.03, composed in the wrist body frame), 20 joint-target deltas (x0.2 rad, clamped to the ctrl range) (`warp_action.py:584-594`, config.yaml:376-378). Targets accumulate. The tick-driven scripted wrist-z lift (`_stage_wrist_lift_kernel`, `grasping_core.py:2845-2869`, ENV.md "Episode") modifies the wrist part of the action in the tick stages 1/2 (wrist xy/rot frozen, fingers slowed `STAGE_FINGER_SLOW 0.5`, config.yaml:309-312); it reads the TICK stage buffer, not the obs-driven student stage (`bind_stage_buffer(self.stage_wp)` `:1157`). A real controller must reproduce that lift script or the equivalent.
- Controller side stateful items to implement: obs-stage machine (counter, wrist-z anchor), frozen-view cache, history ring, previous command, re-grasp head + 10-tick counter, spawn position, tick clock if the one-hot leak is kept.

## Unknown / not found

- The obs `table_height` for the Wuji teacher (config says `with_table:false` with `table_height 0.6`): the effective value of `site_z_above_table` offset and BPS mask plane not established (`grasping_core.py:2944, 4665` read `sampled_env.table_height`; not traced).
- Student stage thresholds after autocal for Wuji (`stage_hc_dist_m`, `stage_near_ticks`, wrist-z proxy): need a run; defaults 0.06 m / 5 / 0.10 m.
- Contents of the `.pt` checkpoints (binary, not opened); parameter counts are my arithmetic, not code output.
- Whether the Wuji left BPS/hand-centre is correct: marked provisional in the source (`rh_info.py:28-31`, `lh_info.py:8-9`).
- `Training.n_pcd: 2048` - no consumer found; points used = 1024.
- Exact camera extrinsics convention vs. the real scene: world frame of the simulator (object near origin) assumed (inference).

## Differences from the paper / docs

- History: paper k = 10 with LSTM/history; code uses stacked MLP frames, K = 3 (config), no recurrence. DISTILL.md says "history of joint angles + torque proxy (+ last action) x K" and the yaml says it is for the re-grasp regressor; the actor consumes it too unless `actor_drop_hist` (default false).
- Paper observation lists "link-to-object and link-to-table distances"; code gives 3-vectors to the nearest object surface point (48) and only the height above the table plane (17). "Wrist-object displacement" = `obj_pose_diff`, which the student never sees (always zeroed) - but the student does see object-relative vectors in stage 0.
- Paper "grasp command [q_ref - q, b_ref, target wrist orientation]": code `qpos_tax_err` (with 0.1 rad dead zone), finger_link_mask (17, sensor space), `rot6d` = current minus target (6 values, world frame). `target_R` in the code is a jittered copy of the initial wrist orientation (`target_sampling.py:32-36`), not a separately planned orientation.
- Paper "wrist and object velocities" (cvel): the actor uses pose finite differences, the old cvel kernel remains only in the critic (`grasping_core.py:2995-2999`).
- ENV.md action line "wrist dxyz (3) | dRot (3) | (3 reserved) | fingers" vs code: 3 + 6D residual rotation (6) + n_ctrl.
- DISTILL.md "episode clock ep_step_norm zeroed": only 1 of the 4 ep_stage columns; two tick-based stage one-hots stay (section 4).
- DISTILL.md "object pose tracked only during approach": site_pcd_err / hand_center_pcd_err / lift_target_vec are live only in stage 0 (then zero); obj_pose_diff is always zero.
- BPS gamma: yaml `bps_gamma` is not what the kernel uses (class attr `BPS_GAMMA 25.0`); same value.
- Class defaults vs config in force: `LIFT_STEP 75/HOLD_STEP 120` (`grasping_core.py:840-841`) vs 90/140 (config.yaml:263-264); `STUDENT_BLIND_NEAR_M 0.03` vs 0.0; `STUDENT_DROP_*`, `PV_*_NOISE`, `STUDENT_HIST_K 0` vs distill yaml values; the yaml values are in force for a distilled student.
- Pretrained Wuji teacher is a RIGHT-hand run (`hand_type_list: [right]`, config.yaml:3-4, `dual_hand: true`); the target is the left hand (mirrored, hand-centre provisional).
- Paper: PPO with asymmetric critic for the teacher; DAgger then PPO for the student. The code matches, plus MSE+KL loss, aux heads and the KL anchor annealing (1.0 -> 0.15) which the paper summary does not mention.

## Implications for a real pick-carry-place controller

- The policy is a pure feed-forward function (1476 floats -> 29 floats via tanh(loc)); there is nothing else to export. A deployment wrapper must rebuild the exact observation vector (order, normaliser buffers, passthrough mask, the 1024-wide BPS tail last) and the stage machine, history ring, command memory and re-grasp counter, all of which live in the simulator env code, not in the network.
- A genuine perception requirement remains: live object pose AND a complete object surface model during the whole approach (site/hand-centre nearest-surface vectors and the stage-0 distance gate come from the true full cloud), plus one noisy partial depth frame at the start for the BPS. After grasp the policy is blind by design; carry/place therefore needs a separate method (place target, table height) - nothing in this observation tells the policy where to put the object (lift target = spawn + 0.1 m only).
- The wrist is driven by relative deltas applied to the wrist pose (mocap in sim); the real arm needs a Cartesian/IK servo that tracks `target = current + delta` at 25 Hz, plus the scripted lift routine started by the tick clock that the sim applies outside the network. Choose whether to keep the tick-based stage one-hots (they reach the network) or retrain without them.
- Supply the same proprioception semantics: `torque_proxy` is commanded minus measured angle (stall indicator) - the real hand must report measured joint angles and the controller must keep the unclamped/clamped setpoint convention; contact is replaced by this plus the history.
- Match the training noise model if reusing the student: depth noise 3 mm, 5 % dropout, camera 1 cm; history skip 35 %, history noise 0.03, 25 % one-tick action delay; real latency and jitter must stay inside that envelope.
- Frames and calibration: hand-centre transform for the left hand is provisional, the BPS box is hand-centre-local (0.25 x 0.3 x 0.3 m), the camera must be calibrated into the arm/world frame once per attempt; the table/support plane height is used by site heights and the BPS mask.
- Failure handling is learnt: the re-grasp head (247 -> 1, threshold 0.5, 10 consecutive ticks) rewinds the stage to approach; a real system should keep a supervisor (force/slip checks, workspace limits) on top, since the head's precision is the known weak point (head-only post-RL mode is provided because of many false positives, `distill.py:933-939`).
- Distillation recipe is re-usable for the Wuji left hand but needs: a Wuji distill yaml (teacher override), a left-hand teacher (the bundled one is right-hand), and likely re-calibration of the hand-centre; budget about 3 h on an RTX 5090 per DISTILL.md.
