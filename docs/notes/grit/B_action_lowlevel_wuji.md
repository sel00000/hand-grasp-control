# B - Action interface, low-level actuation model, Wuji Hand 2 model, taxonomy table (GRIT)

REPO = the root of the GRIT code release (`Grasping_with_Sparse_Taxonomy`, MIT license), as distributed with arXiv:2604.04138
All citations are `path:line` relative to REPO. Values-in-force come from
`pretrained/wuji_hand2_grasping_teacher/config.yaml` (called CFG below) unless stated.
Read-only analysis; nothing was executed.

Control timing in force: `ctrl_dt: 0.04` (CFG:125), `sim_dt: 0.005` (CFG:126), `rl_env.sim_nstep: 8` (CFG:375)
-> 25 Hz policy, 200 Hz physics, 8 substeps per action. mocap target and `ctrl` are written once per
control step and held constant over the 8 substeps (`grit/training/rl_env_base.py:1531-1544`, `warp_action.py:1032-1096`).

## 1. Action vector

Layout (width = 3 + 6 + n_ctrl = **29** for Wuji, n_ctrl = 20):
`[0:3] wrist xyz delta | [3:9] wrist rotation as 6D residual | [9:29] finger deltas`
(`grit/util/warp_action.py:11-36`, offsets `:774-779`). ENV.md says "Δrot (3) | (3 reserved)" (`docs/ENV.md:84`);
the code has NO reserved slots: entries 3..8 are a 6D rotation (Zhou et al.) - see Differences.

Scaling constants in force (CFG:374-384): `xyz_scale 0.015` m, `rot_scale 0.03`, `finger_scale 0.2` rad,
`use_deadzone: false` (deadzones off; xyz 0.005 m / rot 1 deg / finger 0 are inert). Class defaults
(0.005 / 0.1 / 0.02, `rl_env_base.py:916-918`; applier `0.005 / 1.0 / 0.02`, `warp_action.py:655-657`) are overridden.
The policy head is `normal_tanh_mlp` (CFG:30), i.e. actions in [-1,1]. No further clip of the action vector is
applied in the env/kernel (I found no clip in `rl_env_base.step` `:1515-1535` or the apply kernel). (inference: bound comes from tanh.)

**Finger action mode: `delta` (class default, `finger_action_mode` not set in CFG; `rl_env_base.py:939`, `warp_action.py:686`).**
Finger targets are therefore deltas **from the MEASURED joint angle, not from the previous target** (`warp_action.py:520-534`):

    base    = qpos[joint_i]                      # realised angle, re-anchored every control step
    new_c   = base + a_i * finger_scale          # a_i in [-1,1], finger_scale = 0.2 rad
    raw_target_export = new_c                    # un-clamped copy for the joint-limit penalty (:538)
    ctrl_i  = clamp(new_c, ctrlrange_i.min, ctrlrange_i.max)   # :539-543

No low-pass, no rate limit, no integrator in this mode. Other modes exist but are NOT used by the Wuji teacher:
`abs` (ctrl = cmin + (a+1)/2 (cmax-cmin), :513-519), `integ` (prev setpoint + a*scale, lead clamp `finger_lead_max_rad 0.2`,
leak `finger_leak 1.0`, :484-496), `hist` (FIR mean over K=4 past actions, :497-512). Comments in the kernel state the delta mode
makes "action noise become force noise" (:173-177). So the paper's "targets accumulate (target = current + delta)" is
literally "current measured angle + delta".
Consequences: setpoint offset from the joint is at most 0.2 rad per step (11.5 deg); servo force at that offset =
kp * 0.2 = 4 N·m, above the actuator force cap (see section 3) so the fingers are force-limited, not position-limited, when pressing.
Max finger setpoint speed implied: 0.2 rad / 0.04 s = 5 rad/s offset-rate (the realised joint speed is lower: set by servo + damping).

Action-scale decay curriculum: `XYZ_SCALE_TARGET_FRAC 1.0` (CFG:275) = **off** in the Wuji teacher (decay window 30M->80M steps is inert).
Code: `grasping_core.py:2668-2690` (linear decay of `applier.xyz_scale` to base*frac). Only xyz is touched; rot_scale and finger_scale have no decay.
`WRIST_SLOW_FACTOR 1.0` (CFG:306-308) = off (would shrink xyz near the object, `fd_vel.py` slow kernel).

Stage gating that edits the action in place (details section 2): lift stage (ep_step 90-140) and hold stage (>=140) set rotation entries to 0,
multiply finger actions by `STAGE_FINGER_SLOW 0.5` (CFG:310) and replace/zero the xyz entries (`fd_vel.py:497-553`).

## 2. Wrist

Mocap body `wuji_rh:mocap` is welded to the free palm `wuji_rh_palm` (XML:34-38, weld XML:312). Kernel `warp_action.py:329-419`:

* Translation, **wrist-local frame**: `dxyz_world = R_wrist * (a_xyz * 0.015)` (:331-343); default
  convention `mocap_pos = xpos[wrist_palm] + dxyz_world` (:344-346), i.e. anchored to the REALISED palm position, not to the previous target.
* Rotation: `a1 = (a3+1, a4, a5)`, `a2 = (a6, a7+1, a8)` (identity bias built into the kernel, :366-371) -> Gram-Schmidt -> `R_delta`
  (`_gram_schmidt_6d`, :71) -> quaternion -> SLERP scaled by `rot_scale` (angle * 0.03, :376-384) -> body-frame compose
  `new_quat = cur_quat (x) delta_quat` (:403-404) -> normalised -> `mocap_quat` (:411-419). Zero action = identity = no rotation.
* Max wrist speed implied (commanded target offset per control step, before servo lag):
  translation <= 0.015 m per axis (0.026 m on the diagonal) per 0.04 s = **0.375 m/s per axis, 0.65 m/s diagonal**;
  rotation: decoded 6D angle is at most about pi (inference) times 0.03 = <= 0.094 rad/step = **<= ~2.4 rad/s (135 deg/s)**; typical much lower.
  Realised motion is lower: code comments state only ~25 % of a commanded step is realised through weld lag
  ("~2.4 mm realised per 10 mm commanded", `grasping_core.py:932-934`; "only ~25% of a command is realised", `warp_action.py:259-261`),
  so realised free-space approach speed is roughly 0.1 m/s per axis (inference from those comments).
* Weld coupling (XML:312): `<weld ... anchor="0 0 0" solimp="0.9 0.95 0.001" solref="0.04 1"/>`: time constant 0.04 s (= 1 control step = 8 substeps),
  damping ratio 1 (critically damped), impedance 0.9-0.95; soft, no force cap other than constraint impedance. Palm free joint:
  `damping 3.0, armature 0.25` (XML:39) on all 6 dofs. Palm+wrist inertial mass 0.2323 kg (XML:47). **No gravity compensation** on the hand
  (`grep gravcomp` finds nothing): the weld carries the hand's weight, causing sag; `ANTIGRAV_*` acts only on the object (CFG:272-274;
  `grasping_core.py:2695-2711`). Code comment: weld sag/ratchet -24 mm of wrist drop over a 40-step hold with realised anchoring (`warp_action.py:256-260`).

Stage-dependent wrist rules (class `_stage_action_jax_gate_kernel`, `grit/training/rl_envs/grasping_kernels/fd_vel.py:444-553`, enabled by
`STAGE_ACTION_JAX_MODE: true` CFG:309; launched at `grasping_core.py:2821-2840`):

| phase | ep_step | what the code does |
|---|---|---|
| approach | 0..89 | full policy control, realised-anchor convention (`pos_hold=0`) |
| lift | 90..139 | rotation 6 entries = 0 (identity residual); finger actions *0.5; `rot_hold=1` (rotation target frozen, no mocap_quat write); xyz REPLACED by a rule: world +z lift `max(0.004*exp(-0.25*max(0,5-t)), 0.004)` = **4 mm/step = 0.1 m/s** (CFG:266-269), converted into wrist-local action units (:549-553); `pos_hold=2` = integrate target `mocap += dz` (apply kernel :347-355) with z-lead cap `WRIST_TARGET_LEAD_MAX_M 0.04` (CFG:313, set at `grasping_core.py:1169`) so target never leads realised wrist by >4 cm in z; stops (xyz=0, `pos_hold=1`) once object lift >= `LIFT_TARGET_M 0.1` (:524-539) |
| hold | 140..269 | xyz = 0, rotation 0, finger *0.5; `pos_hold=1` and `rot_hold=1`: **mocap write skipped** -> target frozen at last value so the weld keeps holding (no re-anchoring sag) (:507-515) |

* "wrist target frozen" = `wrist_pos_hold=1`/`wrist_rot_hold=1`: kernel skips the mocap write (`warp_action.py:344-356, 411`).
* "xy frozen": in the JAX gate the policy xyz is dropped in lift/hold (lift uses only world-z; hold uses none). In effect wrist xy/rotation cannot change after step 90.
* "fingers slowed": `action_fingers *= STAGE_FINGER_SLOW (0.5)` for ep_step >= LIFT_STEP (:500-501; CFG:310; class default 0.2 `grasping_core.py:922`, CFG wins).
* `LIFT_WRIST_RISE_CAP_M` not in CFG -> class default 0.0 = off (`grasping_core.py:918`). `rot_lead_max_rad 0.0`, `rot_leak 0.0` (`warp_action.py:869-870`),
  `rot_hold=2` is never set by the grasping task (only 0/1).
* Retry (CFG:329-336) rewinds the stage clock to step 50 (= 90-40) if the object is dropped/not lifted (not in this topic; `docs/ENV.md:41-45`).

## 3. Finger actuators of the Wuji model

Actuator type: MuJoCo `<position>` servo, joint transmission, `kp="20.0" dampratio="1.0"` on all 20 (XML:225-262), tuned from official gains
("kp=20 dampratio=1, default joint damping 0.05; armature/ranges/forcerange unchanged", `asset/dextrous_hand/wuji_hand2/SOURCE.md:42-48`).
Official untouched gains are kept upstream in `*_official_gains.xml` (not shipped in this download; SOURCE.md:43-44). Upstream notes drive gains await Hand 2 system identification (SOURCE.md:21-22).

* kv: `dampratio=1` => MuJoCo computes `kv = 2*sqrt(kp * I_eff)` at compile time (not stored in XML). Lower bound from armature alone (0.0002): kv >= 0.126; real value larger (link inertia). Exact kv not readable without compiling (Unknown).
* Joint damping 0.05 (default, XML:8) on every finger joint, armature 0.0002 default (XML:8); explicit `armature="0.0005"` on 6 joints:
  thumb cmc_flex, thumb cmc_abd, and the 4 finger mcp_flex (XML:53,59,86,120,154,188).
* frictionloss: none in the XML (no `frictionloss` attribute anywhere) -> 0.
* Joint-level `actuatorfrcrange` (XML:53 etc.) duplicates the actuator forcerange (see table).
* Reset/target step response of the tuned servo: t90 ~ 0.09 s, overshoot <1 %, steady error 4e-4 rad at sim_dt 0.005 (SOURCE.md:46-48).

**`finger_gain` override** (`grit/util/hand_utils.py:293-418`, called from `grit/training/orchestrator/base.py:849-851` at env build):
`apply_finger_gain_override` rewrites each joint-transmission position servo (kp -> gainprm[0], biasprm[1]=-kp; kv from `kv`, or `kv_mode`
critical = `2*sqrt(kp*armature)` / scale / fixed; optional `damping_scale` multiplies `dof_damping`; optional `forcerange` sets `actuator_forcerange=±value`, `forcelimited=1`).
Precedence per key (hand_utils.py:368-374): env var `GRIT_FINGER_{KP,KV,DAMPING_SCALE,FORCERANGE,KV_MODE}` > training cfg `finger_gain.<key>` if non-null > hand yaml `config/wuji_hand2/grit_<type>.yaml finger_gain.<key>`.
Values in force for the Wuji teacher: CFG:127-132 has `kp null, kv null, damping_scale null, kv_mode critical, forcerange null` => kp/kv/damping untouched (XML values: kp 20, dampratio 1, damping 0.05);
**forcerange falls through to the hand yaml: `finger_gain.forcerange: 2.0` ("approximate real-robot finger torque limit", `config/wuji_hand2/grit_right.yaml:42-43`, identical in grit_left.yaml:42-43)**.
=> every one of the 20 actuators gets `forcerange = ±2.0 N·m` at build, which RAISES the XML caps of the thumb (0.6/0.3), distal/pip joints (0.3) and abduction joints (0.2) by up to 10x and leaves the 2.0 flex-mcp ones unchanged.
Caveat (Unknown): the joints also carry `actuatorfrcrange` (±0.6/0.3/2/0.2, XML joint lines) which the override does NOT touch; whether mujoco_warp enforces `jnt_actfrcrange` could not be verified (mujoco_warp is not installed here; no repo code references it). If enforced, the XML caps remain effective; if not, ±2.0 applies to all. Treat the true per-joint cap used in training as "XML value or 2.0" until checked.
`apply_finger_gain_override` also notes that kp raises contact force (force = kp * penetration) and recommends low forcerange (hand_utils.py:310-319).
`grit/util/warp_actuator_gain.py` (`PerWorldFingerGains`) is a per-world kp/kv domain-randomisation helper (expands gainprm/biasprm to (NWORLD, nu), `set(kp, kv)`, `randomize`, critical damping `kv = kv0*sqrt(kp/kp0)`, :60-150); with `do_domain_randomize: False` in the hand yaml (grit_right.yaml:18) and no use found in the Wuji run config, not active for the teacher. (inference: not instantiated; I did not trace callers.)

### 20-actuator table (XML order = qpos / ctrl / action index; XML:225-262)

kp = 20 N·m/rad for all; "XML cap" = XML `forcerange` ; "applied cap" = ±2.0 from hand-yaml override (see caveat).

| # | actuator | joint | range rad | range deg | XML cap N·m | applied cap |
|---|---|---|---|---|---|---|
| 0 | wuji_rh_THJ0 | thumb_cmc_flex | -0.700 .. 1.291 | -40.1 .. 74.0 | 0.6 | 2.0 |
| 1 | wuji_rh_THJ1 | thumb_cmc_abd | -1.484 .. 0.698 | -85.0 .. 40.0 | 0.6 | 2.0 |
| 2 | wuji_rh_THJ2 | thumb_mcp | -0.500 .. 1.570 | -28.6 .. 90.0 | 0.3 | 2.0 |
| 3 | wuji_rh_THJ3 | thumb_ip | -0.500 .. 1.570 | -28.6 .. 90.0 | 0.3 | 2.0 |
| 4 | wuji_rh_FFJ0 | index_finger_mcp_flex | -0.200 .. 1.570 | -11.5 .. 90.0 | 2.0 | 2.0 |
| 5 | wuji_rh_FFJ1 | index_finger_mcp_abd | -0.698 .. 0.300 | -40.0 .. 17.2 | 0.2 | 2.0 |
| 6 | wuji_rh_FFJ2 | index_finger_pip | -0.250 .. 2.094 | -14.3 .. 120.0 | 0.3 | 2.0 |
| 7 | wuji_rh_FFJ3 | index_finger_dip | -0.250 .. 1.570 | -14.3 .. 90.0 | 0.3 | 2.0 |
| 8 | wuji_rh_MFJ0 | middle_finger_mcp_flex | -0.200 .. 1.570 | -11.5 .. 90.0 | 2.0 | 2.0 |
| 9 | wuji_rh_MFJ1 | middle_finger_mcp_abd | -0.300 .. 0.300 | -17.2 .. 17.2 | 0.2 | 2.0 |
| 10 | wuji_rh_MFJ2 | middle_finger_pip | -0.250 .. 2.094 | -14.3 .. 120.0 | 0.3 | 2.0 |
| 11 | wuji_rh_MFJ3 | middle_finger_dip | -0.250 .. 1.570 | -14.3 .. 90.0 | 0.3 | 2.0 |
| 12 | wuji_rh_RFJ0 | ring_finger_mcp_flex | -0.200 .. 1.570 | -11.5 .. 90.0 | 2.0 | 2.0 |
| 13 | wuji_rh_RFJ1 | ring_finger_mcp_abd | -0.300 .. 0.300 | -17.2 .. 17.2 | 0.2 | 2.0 |
| 14 | wuji_rh_RFJ2 | ring_finger_pip | -0.250 .. 2.094 | -14.3 .. 120.0 | 0.3 | 2.0 |
| 15 | wuji_rh_RFJ3 | ring_finger_dip | -0.250 .. 1.570 | -14.3 .. 90.0 | 0.3 | 2.0 |
| 16 | wuji_rh_LFJ0 | pinky_mcp_flex | -0.200 .. 1.570 | -11.5 .. 90.0 | 2.0 | 2.0 |
| 17 | wuji_rh_LFJ1 | pinky_mcp_abd | -0.300 .. 0.698 | -17.2 .. 40.0 | 0.2 | 2.0 |
| 18 | wuji_rh_LFJ2 | pinky_pip | -0.250 .. 2.094 | -14.3 .. 120.0 | 0.3 | 2.0 |
| 19 | wuji_rh_LFJ3 | pinky_dip | -0.250 .. 1.570 | -14.3 .. 90.0 | 0.3 | 2.0 |

Joint ranges here are NARROWED from the upstream ones (the upstream values are kept as XML comments, e.g. thumb_cmc_flex -1.187..1.291, mcp_flex -1.047..1.57, abd +-0.698), contradicting SOURCE.md's "ranges unchanged" (SOURCE.md:47-48; XML:52-53, 65-66, 85-86 ...). Joint names carry the `wuji_rh_` prefix (full: `wuji_rh_thumb_cmc_flex` ...).
Joint order per finger: **flex-mcp, ABD, pip, dip** (abduction is the 2nd joint, not the 1st as in other hands; `hand_info/wuji_hand2/rh_info.py:12-26`).
Abduction sign: for the index finger the abd range is -0.698..+0.3 (asymmetric, toward negative), pinky -0.3..+0.698: so each outer finger can only spread outward by 17-40 deg and has a larger travel in the direction away from the centre (inference from ranges).

## 4. Wuji Hand 2 model structure

Source: Wuji `wuji-description` v2026.7.23 (commit 1407bee) `hand2/hand2_beta1/body/mjcf/right.xml`, MIT (SOURCE.md:3-11). The Grit variant is generated by `scripts/asset_tools/build_wuji_hand2_xml.py` (SOURCE.md:32-40; **that script and the `lh` XML are NOT in this download**: `scripts/` has only distill/eval/train/... and `asset/dextrous_hand/wuji_hand2/` has only the `rh` XML). Hence HANDS.md "Only right hands are shipped" (`docs/HANDS.md:12`) although `grit_left.yaml` and `lh_info.py` exist.

Model-level: `<compiler angle=radian autolimits>`, `<option integrator="implicitfast" cone="elliptic" impratio="10"/>` (XML:5-6; see section 7 for overrides).

Body tree (XML:34-221): `wuji_rh:mocap` (mocap, pos 0 0 1) ; `wuji_rh_palm` (free joint `wuji_rh_free_joint`, pos 0 0 1) -> `wuji_r_wrist` (rotated quat 0 .707 .707 0 into the shared convention: fingers +Z, palm +X, thumb +Y, SOURCE.md:34-35) -> children: `wuji_r_arm_part` (forearm box) and 5 fingers:
thumb: `wuji_r_thumb_proximal`(cmc_flex) -> `_proximal_abd`(cmc_abd) -> `_middle`(mcp) -> `_distal`(ip);
index/middle/ring/pinky: `wuji_r_<finger>_proximal`(mcp_flex) -> `_proximal_abd`(mcp_abd) -> `_middle`(pip) -> `_distal`(dip).
Finger names: thumb, index_finger, middle_finger, ring_finger, pinky. Total 31 bodies in `rh_body_parts` (palm + 5x(4 links + `_end` + `_face_end`), rh_info.py:51-57).
Fingertip bodies under each distal link: `wuji_r_{th,ff,mf,rf,lf}_end` (pos z -0.02375; thumb -0.02878) and `_face_end` (pos y +0.006, z -0.01675; ring y 0.008; thumb z -0.02178); additionally original tip sites `wuji_rh_<finger>_tip` (group 3) (XML:71-72, 78, 105-106, 112 ...).
Naming map: repo uses `wuji_rh_*` for joints/actuators/sites/sensors and `wuji_r_*` for bodies (rh_info.py:9-10; SOURCE.md:37-39); the generic attribute prefix `rh_*` in `rh_info.py` (`rh_mocap_name`, `rh_wrist_base_name`, `rh_hand_center`...) is a scheme shared with all hands (`mirror.py:14-17`). Left: `wuji_rh:`->`wuji_lh:`, `wuji_rh_`->`wuji_lh_`, `wuji_r_`->`wuji_l_` (`lh_info.py:13-17`). Vendor (upstream) names are not in the repo except SOURCE.md's statement that they were renamed; actuators use Shadow-style `THJ0..LFJ3` (XML:225-262). The upstream names `right.xml` etc. could not be read (Unknown). Palm mass 0.2323 kg; finger link masses 0.0078-0.0358 kg; per-finger sum ~ 0.07-0.14 kg (XML inertials).

Collision/visual geoms: per link two mesh geoms: visual group 1 (contype 0, density 0) + group 2 translucent mesh (default contype/conaffinity = 1, i.e. THE collision geom is the group-2 mesh) ; `geom_collision_type: mesh` (CFG:373). Arm box geom `wuji_r_arm_part`: box half-size 0.06 x 0.06 x 0.08 at z=+0.1 in wrist frame, contype/conaffinity 1 (XML:43-46) (SOURCE.md quotes the common 0.08 x 0.08 x 0.12 m arm box; the XML box is 0.12 x 0.12 x 0.16 m full size - mismatch, see Differences). Contact excludes: 10 pairs proximal/abd bodies vs wrist (XML:265-274).

Touch / contact sensors (XML:277-309):
* 17 `<touch>` sensors on box sites: palm (`wuji_rh_palm_body_touch`, site `wuji_rh_palm_touch` box 0.046x0.02x0.036), forearm (`wuji_r_arm_part_touch`, site half-size 0.067x0.074x0.09), then per finger 3 sites: `proximal_abd`, `middle`, `distal` (thumb: th_proximal_abd, th_middle, th_distal; fingers ff/mf/rf/lf). There is NO touch site on the flex-knuckle link `*_proximal` (the mcp_flex body): the "mcp" role in `rh_af_parts` is the flex body, but the sensor box of that finger segment sits on `*_proximal_abd` (rh_info.py:58-59).
  => **n_sensors = n_sites = 17 (palm, arm, 15 finger-link sites)**; sensor order `palm, forearm, (proximal_abd, middle, distal) x (th, ff, mf, rf, lf)` (rh_info.py:68-77). Default `finger_link_mask` = ones with forearm slot 1 zeroed (`grasping_core.py:1272-1278`). Observation `site_pcd_err` uses n_sites-1 = 16 (3 each) (docs/ENV.md:61; inference of the "-1").
* Contact "slots": 16 per category = palm + 15 finger-link stems: `hand_contact_sensors_for_object = wuji_rh_{stem}_body_obj_contact`, `..._table_contact`, `..._self_coll` (rh_info.py:78-82). The XML only contains the 16 `*_self_coll` `<contact>` sensors (`reduce="maxforce" num=1 data="found force pos normal"`, XML:294-309: body vs subtree of the palm); `_body_obj_contact` and `_table_contact` sensors are not in the hand XML and are generated at scene composition (`orchestrator/base.py:1555-1620` consumes those names; generator not traced - Unknown). => n_slots = 16 (inference), per_slot_contact obs = 4 * 16 = 64 floats.
* Forearm-box: the box sensor is bigger than the box geom (0.067x0.074x0.09 vs 0.06x0.06x0.08 half sizes), so it senses near-contact.

Hand-centre frame and groups (`rh_info.py`):
* `rh_hand_center` 4x4 (rh_info.py:46-49): rotation about Y by ~15.7 deg (cos 0.96288, sin 0.26994), translation (0.02541, 0.00124, 0.075) in the palm frame; **PROVISIONAL** ("TODO(hand_center)", :28-31, computed at rest pose by recipe: thumb distal -> 0.33*mean(ff,mf,rf tips), heading from palm site, Y zeroed). Left: translation Y negated (`mirror.py:62-64`).
* `anchor_body_name = wuji_r_middle_finger_proximal` (:84). `tip_body_idx=[4,7,10,13,16]`, `tip_end_name="_end"`, `finger_motor_num 20`, `hand_qvel_num 26` (=6 free + 20) (:87-93). `rh_af_parts` = palm + (mcp flex body, middle, tip) x 5 = 16 (:60-66).
* `rh_*_tip_name` lists: [`_end`, `_face_end`, `<finger>_distal_touch`] per finger (:40-44). `ctrl_joint_idx` = identity 0..19 (:91).
* Finger groups are NAME-based (no hard-coded order): substring matching on body names, e.g. 'thumb','index_finger','middle_finger','ring_finger','pinky','wrist' (annotation file header, wuji_hand2_taxonomy_annotation.py:1-21); actuator groups via 'thj','ffj','mfj','rfj','lfj'.
* "Contact weights": rh_info.py has NO weight table (the `finger_weights` array referenced in `grasping_core.py:3237-3251` is not defined in Wuji rh_info.py; origin not traced -> Unknown). Legacy constants `wrist_transl_scale 80, wrist_rot_scale 40, finger_action_scale 5.0` (rh_info.py:95-98) are only copied onto HandUtils (`hand_utils.py:2020-2022`) and unused by the action path (inference: no reader found by grep).

## 5. Taxonomy annotation for Wuji

File: `grit/util/hand_info/wuji_hand2/wuji_hand2_taxonomy_annotation.py` (508 lines). Poses are APPROXIMATE: transferred from the Tesollo taxonomy via a learned tesollo->wuji IK, mean normalised flexion error 0.122, 2026-08-31 (:3-8); "re-label any pose with notebook 05~08_fk_taxonomy" (notebooks not in repo).
Data structure: one module-level dict per class with keys:
`qpos` (np.array, 20, XML joint order thumb(cmc_flex,cmc_abd,mcp,ip) | index(mcp_flex,mcp_abd,pip,dip) | middle | ring | pinky),
`specific_finger_names` (active finger/body substrings, 'wrist' = palm), `specific_sensor_names` (same), `specific_ctrl_names` (active actuator substrings 'thj','ffj',...),
`hand_face_dir_idx_in_mat` / `hand_face_dir_sign` (16 = palm + 3 links x 5 fingers: which column of the site rotation matrix is the pad normal, +Y = column 1 by default; lateral/writing_tripod use column 0 for index/middle),
`hand_af_dir_idx_in_mat` / `hand_af_dir_sign` (11 entries), `do_finger_tip` (bool; True for prismatic_4/3/2, tripod, tip_pinch, ... i.e. fingertip-contact grasps); list `taxonomy_name_list` (:470-505).
**30 classes** (names verbatim, incl. typos): large_diameter, small_diameter, medium_diameter, adducted_thumb, light_tool, prismatic_4_finger, prismatic_3_finger, prismatic_2_finger, palmar_pinch, power_disk, power_sphere, precision_disk, precision_sphere, tripod, fixed_hook, lateral, index_finger_extension, extension_type, writing_tripod, parallel_extension, tip_pinch, lateral_tripod, shpere_4_finger, quadpod, shpere_3_finger, stick, palmar, ring, ventral, inferior_pincer.

Representative classes (qpos in rad, order [THJ0 THJ1 THJ2 THJ3 | FFJ0 FFJ1 FFJ2 FFJ3 | MFJ0 MFJ1 MFJ2 MFJ3 | RFJ0 RFJ1 RFJ2 RFJ3 | LFJ0 LFJ1 LFJ2 LFJ3]):

| class | qpos | active (specific_finger_names) | do_finger_tip |
|---|---|---|---|
| large_diameter (power, wrap) :27-39 | 1.103 -0.712 0.085 1.061 \| 0.693 -0.290 0.707 0.702 \| 0.537 -0.137 0.826 0.517 \| 0.549 -0.025 0.788 0.535 \| 0.563 0.136 0.825 0.765 | wrist, thumb, index, middle, ring, pinky (all 5 + palm) | False |
| tripod (precision) :223-235 | 0.982 -0.596 0.116 0.958 \| 0.603 -0.215 1.438 0.024 \| 0.857 -0.097 1.207 0.051 \| 0.796 0.091 1.853 1.383 \| 1.407 0.361 1.745 1.114 | thumb, index_finger, middle_finger (no palm) | True |
| tip_pinch :327-339 | 0.867 -0.549 0.185 1.040 \| 0.758 -0.068 1.012 0.490 \| 0.377 0.057 0.075 0.312 \| 0.415 0.107 0.092 0.252 \| 0.163 0.187 0.649 0.956 | thumb, index_finger | True |
| lateral :253-265 | 0.389 -0.262 0.330 1.276 \| 0.541 -0.198 1.620 1.435 \| 0.806 -0.072 1.840 1.419 \| 0.795 -0.096 1.818 1.331 \| 1.261 0.244 1.731 1.338 | wrist, thumb, index_finger; face dir for index = column 0 (+X radial side) | False |
Other noteworthy: power_sphere/power_disk full hand; prismatic_2_finger = wrist+thumb+index+middle; inferior_pincer = wrist+thumb+index; fixed_hook = wrist+4 fingers without thumb; for fingertip-pinch grasps the inactive fingers keep their own curl poses (tripod: ring/pinky curled 1.85/1.38; tip_pinch: ring/pinky near extended 0.09/0.25), i.e. the non-active ("rest") joints are also targets, tracked with the tight 0.2 rad band.
Large_diameter closes the fingers moderately: finger mcp_flex ~0.5-0.7, pip ~0.7-0.83, dip 0.52-0.77, thumb cmc_flex 1.10, cmc_abd -0.71 (opposed), ip 1.06.

How the target is used (all derived from ONE random `tax_idx` per reset, `grasping_core.py:4420-4533`, uniform over rows since `using_taxonomy_names null`, `TAXONOMY_PROB 1.0`, `TAXONOMY_SIZE_CONDITIONED false`, CFG:236,244-246):
* writes 5 cond fields: `target_qpos` (20), `specific_finger_link_mask` (17, 1 for sensor slots whose body matches an active name; forearm slot forced 0), `specific_ctrl_mask` (20, 1 for actuators matching 'thj' etc.), `face_dir_idx_in_mat`, `face_dir_sign`.
* obs `qpos_tax_err` = target_qpos - qpos with deadzone: |err| < `OBS_TAX_ERR_DEADZONE 0.1` -> 0 else raw error (`grasping_kernels/obs.py:38-58`, CFG:247); obs `finger_link_mask` = the 17-dim mask (`obs.py` `_obs_finger_link_mask_kernel`); both are in the actor obs (`docs/ENV.md:66-67`).
* mimic reward (`reward_terms.py:874-960`): `diff_i = |ctrl_i - target_i|` (`MIMIC_ON_CTRL true`, CFG:172 -> COMMANDED target, not measured angle; this keeps the gradient alive when the object blocks the finger); active joints (mask 1) deadzone `MIMIC_ACTIVE_DEADZONE 0.6` rad, rest joints (mask 0) deadzone `MIMIC_REST_DEADZONE 0.2` rad (CFG:173-174); `active = sum(relu(diff-0.6))/(1+n_active)`, `rest = sum(relu(diff-0.2))/(1+n_rest)`, `mimic_mse = active+rest`, `r_mimic = exp(-K_MIMIC * mimic_mse)` with `K_MIMIC 3.5` (CFG:170; class default 4.0); weight `W_MIMIC 0.01` rising to 0.1 between 40M and 120M steps (CFG:169, 291-294); also a constant L1 pressure on rest joints only (`W_MIMIC_NAIVE 0.01 -> 0.05`). So an ACTIVE finger is allowed to deviate 0.6 rad (34 deg) from the template at zero cost - the taxonomy pose is a soft prior, not a setpoint.
* `FINGER_INIT_TAX_PULL_*` (CFG:240-242): with prob 0.6 the reset finger pose is pulled 20-60 % toward the template (inference from names; not traced).
* The mask also drives contact-semantic rewards (`W_SEM_*`, `finger_weights`) - outside this topic.

Mirroring for a LEFT hand (`grit/util/hand_info/mirror.py`, `hand_utils.py:1962-1982`, `lh_info.py`): the left hand is derived from the right data: (1) all `wuji_rh*`/`wuji_r_` strings renamed to `wuji_lh*`/`wuji_l_` in `specific_*_names` and info tables (`mirror.py:26-34, 73-106`); (2) `qpos` multiplied by `QPOS_MIRROR_SIGN = [1]*20` -> **left qpos = right qpos unchanged** (`lh_info.py:19-20`; the comment says in the palm frame the left asset is the Y-mirror and the same qpos gives the mirrored pose; this relies on the upstream left MJCF having mirrored joint conventions; NOT verifiable here because the left XML is missing); (3) every `hand_face_dir_*` entry whose axis index == 1 (the +Y pad normal; ALL default entries) gets its sign negated (-> -Y pad normal for left) (`mirror.py:112-116`); `lateral`/`writing_tripod` index/middle entries (axis 0) keep +X; (4) `rh_hand_center[1,3]` (Y translation) negated, rotation kept (`mirror.py:62-64`). Joint RANGES for the left model are whatever the generated left XML has (unknown; the abduction sign question matters: index -0.698..0.3 on the right).

## 6. Force / effort-like signals

* `torque_proxy` (n_ctrl = 20 floats; actor obs; `grasping_core.py:71-72, 2990-2993`; `grasping_kernels/obs.py:63-91`): `e_i = ctrl_i - qpos[joint_i]` where `ctrl` is `d.ctrl`, i.e. the CLAMPED finger setpoint applied in the step just simulated (including the stage finger slow-down) and `qpos` the angle AFTER the 8 substeps. With `OBS_TORQUE_PROXY_LOG1P true` (CFG:251): `e = sign(e) * log1p(|e|)`. Interpretation: position-servo error ~ torque/kp (spring force = kp*e, capped by forcerange) -> a stall/contact-pressure indicator; it is NOT a measured torque and it is not divided by kp. It is a "passthrough" (not running-mean-normalised) channel (`grasping_core.py:832-838`).
* `student_hist` stores history of joint_qpos / torque_proxy(/action) for the student (docs/ENV.md:74); the student also infers contact "indirectly from joint stall / torque_proxy onset" (`student_view.py:291, 419`).
* Contact force signals: `per_slot_contact` 4*n_slots = object/self/table flags + impulses from the contact sensors; `obj_touch_force` (summed touch-sensor force on the object); `obj_ground_force` (object-table/floor, gated before LIFT_STEP by `OBS_OBJ_GROUND_PRELIFT_GATED true`); all compressed `log1p(clip(f,0,50))/log1p(50)` (`OBS_FORCE_LOG1P true, CAP 50`, CFG:248-250; `obs.py` per-slot kernel). Scaling to force-scaled units: `Training.force_scale_for_state 0.01`, `force_scale_for_reward 0.1` (CFG:25-26). Touch sensors are MuJoCo `touch` sensors on box sites; contact sensors report found/force/pos/normal. No joint-torque or current sensor exists in the model (no `jointactuatorfrc`/`actuatorfrc` sensors in the XML).
* Termination uses crush force `DONE_OBJ_TOUCH 50` (CFG:255), `DONE_OBJ_GROUND_IMPULSE 6.0`.
* `d.ctrl` itself (`raw_ctrl_target`) is exported for the joint-limit penalty (`W_JOINT_LIMIT 0.1`, margin 0.05 rad, CFG:206-207).

## 7. Physics settings

* `sim_dt 0.005`, `sim_nstep 8` (CFG:126, 375). Config key `Opt` (CFG:69-82): `solver 2` (Newton), `cone 1` (elliptic), `iterations 20`, `ls_iterations 15`, `ccd_iterations 15`, `ccd_tolerance 1e-6`, `tolerance 1e-8`, `impratio 5.0`, `gravity [0,0,-9.81]`, `contact_sensor_maxmatch 96`; env builder applies them and enforces `impratio = max(cfg, 5.0)` (`orchestrator/base.py:852-862`); `maxhullvert 64`, `con_per_env 150`, `njmax_muiltiply 8`, `nworld 2048`, mjcf arena 256M (CFG:83-88, 124). The hand XML sets `integrator="implicitfast" cone="elliptic" impratio="10"` (XML:6) but SOURCE.md says the composed scene owns solver/integrator policy (SOURCE.md:23-26); no `integrator` assignment exists in `orchestrator/base.py` (grep) so the XML integrator (implicitfast) is presumably kept and impratio is 5 (cfg) - (inference; compose behaviour not traced).
* Contact friction: hand geoms use MuJoCo defaults (no `friction` in the Wuji XML geoms => 1 0.005 0.0001), condim default 3 (inference). Objects are rebuilt by `hand_utils.build_obj_spec_lst` (:700-720): `friction = Training.friction = (1.2, 0.5, 0.4)` (CFG:17-20; sliding, torsional, rolling), `solref = [max(0.01, 2*sim_dt)=0.01, 1.0]` (hand_utils.py:550-563, i.e. 0.01 at sim_dt 0.005), `solimp = 0.975 0.999 0.001 0.5 2`, `density = 100 kg/m^3` (:713-717). MuJoCo uses the MAX of the two geoms' friction, so hand-object sliding friction ~1.2 (the dataset XMLs themselves say 0.95 0.4 0.3 and solref 0.02, overridden at build; the primitive-object generator uses the same Training.friction, `primitive_object.py:1088, 1310-1320`).
* Floor: `asset/floor/floor_simple_white.xml`: plane, `friction 0.5 0.05 0.01`, `condim 4`, `solref 0.01 7.5`, `solimp 0.99 0.999 0.001 0.5 2` (the file's comment says object timeconst 0.02 - stale). **`Training.with_table: false` in the Wuji teacher CFG:8** => no table; objects rest on the floor (`table_height 0.0` effectively, `orchestrator/base.py:652-661`); the table asset `base_table.xml` (plane, friction 1.0 0.05 0.01, condim 3, solref 0.01 5, solimp 0.95 0.99 0.01 0.5 2) is unused here. The task docs speak of "table" in rewards (table contact) but with the floor.
* Gravity: world gravity on; object has weight; `ANTIGRAV_ALPHA 0.5` at start (upward force 0.5*m*g on the object), linearly decayed to 0 over steps 0-60M of 150M (CFG:272-274, 158; `grasping_core.py:2650-2664, 2695-2711`), so the last 90M steps train with real gravity. The hand is not weightless; the weld (+ the palm's free-joint damping 3 / armature 0.25) holds it, no gravcomp.
* Object mass: density fixed 100 kg/m^3 times mesh volume (mass = volume * 100); no mass range / randomisation found in the grasping core; primitive generator caps `max_mass 0.5 kg` and its own density ranges (`primitive_object.py:489-490, 525`) - not used by the teacher dataset path (GraspXL/RobustDexGrasp objects, CFG:31-45). Object scale: no per-reset scaling found for the YCB path (`size_scale 1.0` is a primitive-generator key, `config/training/base.yaml:53`) -> Unknown. 30 objects `obj_idxs` (CFG:89-121).
* Domain randomisation: `do_domain_randomize False` (hand yaml), no per-world kp/friction randomisation configured in CFG.
* Wrist/hand init: palm pose init at z=1.0 in XML; randomised finger init `randomize_finger_init true` (CFG:379).

## Unknown / not found

* Actual per-joint force cap in training: hand-yaml override sets actuator forcerange ±2.0 for all 20, but joint `actuatorfrcrange` (0.6/0.3/2/0.2) is also present; mujoco_warp's treatment not verifiable here (not installed). Where checked: XML, hand_utils.py:293-418, repo-wide grep for `actfrc`.
* Numeric kv (compile-time from dampratio=1) - cannot be read without compiling; lower bound only.
* Generator of `_body_obj_contact` / `_table_contact` sensors and the exact n_slots (16 assumed); `finger_weights` definition for Wuji ("contact weights"); not in rh_info.py. Looked at: rh_info.py, orchestrator/base.py:1394-1620 (consumers only).
* The left-hand XML, `build_wuji_hand2_xml.py` and `*_official_gains.xml` are not in this download, so left joint ranges/axes and the official gains are unverified; vendor (upstream) joint names are not in the repo.
* Object scale/size randomisation for the dataset objects; object mass range (only density 100 and meshes).
* Whether `PerWorldFingerGains` is instantiated in any Wuji run (no use seen in CFG; callers not traced).
* Exact integrator in force (XML implicitfast vs scene default).
* Observation dimensionality (not asked), `FINGER_INIT_TAX_PULL` details.

## Differences from the paper / docs

* Paper: "action = [delta wrist pose (7), delta joint angles]" and "targets accumulate (target = current + delta)". Code: wrist delta = 3 (xyz, wrist-local) + 6 (6D rotation residual, SLERP-scaled) = 9, not 7; finger target = MEASURED qpos + a*0.2 (re-anchored every step, no accumulation) in the shipped delta mode. Wrist: also re-anchored to the realised pose (target = current pose + delta) in approach, but INTEGRATED (target += delta, capped 4 cm lead) during the scripted lift, and FROZEN in hold. ENV.md:84 says `Δrot (3) | (3 reserved)`: wrong; entries 3..8 are all used.
* Paper: wrist enforced by Baumgarte corrective forces. Code: MuJoCo weld constraint, solref 0.04/1, solimp 0.9/0.95/0.001 (soft), not an explicit Baumgarte force.
* Paper/ENV.md: "wrist Δpose + finger targets are free" in approach but lift/hold are NOT policy driven: after step 90 xyz is a scripted +4 mm/step z lift (target-integrated, stops at 0.1 m object rise), rotation is zero, fingers x0.5; hold freezes the wrist target (ENV.md:38-39 mentions this but the "xy frozen" semantics = whole policy xyz replaced).
* SOURCE.md says joint ranges unchanged (SOURCE.md:47-48); XML narrows ranges (thumb cmc_flex -1.187->-0.7, mcp/ip -1.047->-0.5, mcp_flex -1.047->-0.2, pip/dip -1.047->-0.25, abd +-0.698 -> asymmetric +-0.3).
* SOURCE.md says forearm box 0.08x0.08x0.12 m; XML box half-sizes 0.06 x 0.06 x 0.08 (0.12 x 0.12 x 0.16 m full) (XML:44).
* HANDS.md: `forcerange` "differs per hand" and `finger_gain` in hand yaml overrides XML: for Wuji the yaml raises all actuator caps to ±2.0 (XML 0.2-0.6 for 14 of 20 joints).
* Only the right-hand asset ships although `grit_left.yaml`/`lh_info.py` exist; ENV.md/HANDS.md mention only right hands.
* Class default `STAGE_FINGER_SLOW 0.2` / `K_MIMIC 4.0` / `WRIST_SLOW_*` differ from CFG (0.5 / 3.5 / off); CFG wins. `REWARD_DT` is auto 0.04 in `rl_env_base.py:953` but CFG sets 0.1 (CFG:231).
* No table in the Wuji teacher run (`with_table false`) although the task description speaks of a table; the floor is the support plane.
* Taxonomy poses are approximate transfers from Tesollo (error 0.122), not Wuji-native; active fingers have 0.6 rad zero-cost slack.

## Implications for a real pick-carry-place controller

* Real fingers need a measured-angle-anchored delta interface: command `q_target = q_meas + 0.2*a` at 25 Hz, clamp to the real ctrl range, using the real servo's gains; a hardware PD with kp ~20 N·m/rad and damping ratio 1 at +-2 N·m (or lower per-joint caps) approximates the trained plant. Real current/torque limits per joint (thumb/abd/distal much lower than 2.0 N·m) must be applied, since the policy learned with the 2.0 cap on joints whose XML cap is 0.2-0.3 - a real hand with true caps will press less hard.
* The "force" the policy sees is `torque_proxy` = commanded - measured angle (log-compressed) plus per-link contact flags/impulses; on a real hand use encoder error from the servo (command minus position) and, if available, fingertip touch/current estimates; contact flags per link (16 slots) must be replaced by tactile sensing or estimated from servo error.
* The wrist is a free pose-servo (weld, time constant 0.04 s, critically damped): replace with a Cartesian arm controller/IK taking `target = current + R*(0.015*a)` per 0.04 s; limit linear speed (trained command <= 0.375 m/s per axis; realised ~0.1 m/s) and rotation (<=0.03*angle per step); wrist-local frame for xyz and rotation.
* Lift and hold are scripted: 4 mm/step (0.1 m/s) integrated target in world +z up to 10 cm object rise (stops on measured object height; needs an object-height estimate or a fixed 10 cm lift), then freeze the target; rotation frozen from step 90; finger action x0.5 after step 90. A real controller must reproduce this stage logic (time gates 90/140 steps = 3.6 s / 5.6 s) or replace it with its own state machine; carry and place are NOT trained (episode = approach, lift 10 cm, hold) - the place/release phase must be added (fingers: reverse mimic target, wrist: scripted descent).
* Taxonomy conditioning: the grasp command = 20-dim `target_qpos` + 17-dim link mask; for the LEFT Wuji, the repo's left data is just right qpos with `QPOS_MIRROR_SIGN=+1` and negated face-dir signs; verify joint axes/ranges on the real left hand (especially the abduction and thumb cmc signs) before reusing the table, and re-label (the table is an approximate IK transfer).
* Simulation-only facts the real system lacks: no table (floor only), object density 100 kg/m^3 with friction 1.2, hand weld holds weight with no payload sag model, ANTIGRAV 0.5 early in training; the policy was trained at real gravity only for the last 60 % of steps; calibrate by testing with heavy/light and low-friction objects.
* The finger joint limits in the sim are narrower than upstream (flex mcp -0.2 .. 1.57 etc.); the real hand's soft limits must be set to these ranges or the policy's clamp (`ctrl = clamp(q + 0.2a, ctrlrange)`) must be mirrored in firmware to keep the trained behaviour.
* Latency/rates: policy at 25 Hz with the setpoint held for 40 ms; servo bandwidth must give t90 ~ 0.09 s; the delta-from-measured scheme makes the policy robust to tracking lag but sensitive to encoder noise (action noise becomes force noise) - filter encoder readings at <=25 Hz.
