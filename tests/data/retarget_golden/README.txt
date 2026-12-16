Retargeter regression goldens G1-G4 (plan step S0, package retarget-1), written 2026-12-01
===========================================================================================

What they are
-------------
Output of tools/dance/retarget_dance.py for fixed inputs. A later change that is not meant to move the retargeter's
output must reproduce every array bit for bit. G3 (and G3_keypoints.npz) is the output of the baseline commit a9b48d1
(before the retarget-1 seam). G1, G2 and G4 were written the same way and then rewritten in plan step S4 for the arm_6
drive data in real units (see 'Rewrites' at the end): they are the output of the S4 code. G3 and G4 were rewritten again
in S4 for the end-frame accelerations of motion_io (package motion-check-3): their arrays did not move, only metadata
feasibility numbers; G3's arrays are still a9b48d1's. All four were rewritten in S6 (retarget-3/4/5/7): G1 and G4
arrays for the torque limit's base-acceleration index, G2 and G3 metadata only (see 'Rewrites').

  G1.npz            63-75 clip, crisp_v6 arguments, today's defaults (torque limit on, margin 0.15)
  G2.npz            the same with --no-torque-limit
  G3.npz            the synthetic dancer (tests/golden_retarget.py:dancer_keypoints, heading 0, no turn), defaults
  G3_keypoints.npz  the synthetic dancer's keypoint file G3 was made from; G3 is always run from this file
  G4.npz            the turning 63-75_rot clip with --base-yaw follow --hand-frame joint (the design's G3; see below)
  ("defaults" are those the goldens were made with: since S4 each run also passes --range-margin-fraction 0, since S6
  --no-com-wheels and --arm-frame heading, see 'Commands' and the retarget-6, S6 and retarget-2 entries under
  'Rewrites')

The plan (PLAN.md S0) names G1-G3, with G3 = the synthetic dancer. G4 keeps the case the package design called G3:
base-yaw follow on real data and the only keypoints with joint rotations (the synthetic dancer has none, so
--hand-frame joint falls back to elbow-plane on it). Package verifications in fix_design.json that say "G3" about
follow mode or the rotation warning mean G4, e.g. retarget-4's "G3 prints the rotation warning (peak wz 2.735 rad/s,
12 rad/s^2)": G4's metadata has feasibility.peak_base_velocity.wz 2.735 and peak_base_acceleration.angular 12.0.

Each G*.npz is the motion file the retargeter writes (fps, dof_names, dof_positions, dof_velocities, body_*,
metadata), plus the float64 arrays it was written from: joint_pos_f64 (T, 22) and base_pose_f64 (T, 3).
The crisp_v6 arguments are those of src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz (metadata 'args')
that differ from the defaults: --hip-roll-cost 20 --chest-roll-source pelvis --chest-roll-cost 5 --chest-roll-gain -2.0
(crisp_v6 itself was made with the old URDF and before the torque limit; it is not reproduced and must not be).

Commands (from the repository root)
-----------------------------------
Check a change against the goldens (exit 0 equal; 1 a golden moved, or the synthetic dancer fixture changed: the
lines say which; 2 goldens or keypoints missing). Not in the default test selection: run it after every retarget-*
package.
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py check            # or: check G1 G3
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider -m slow tests/test_retarget_dance.py

Write them again (only for an intended change of the output, and say so in the commit; 'write G3' also rewrites
G3_keypoints.npz, the others leave it alone):
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py write            # or: write G2

A copy of tools/ and tests/ (scratch folder, worktree) that runs with this checkout's .venv imports rby1_lab, and so
the drive data of motion_io (src/rby1_lab/assets/rby1_drive_data.py), from this checkout, not from the copy: set
PYTHONPATH=<copy>/src to check a copy's own drive data.

The same runs from the command line (they write the motion file only, without the *_f64 arrays). Every golden also
takes the legacy switches of tests/golden_retarget.py:LEGACY_ARGUMENTS, the defaults it was made with where a later
package changed them or the owner may (since retarget-6, S4: --range-margin-fraction 0; since retarget-5, S6:
--no-com-wheels, today's default too; since retarget-2, S6: --arm-frame heading):
  K=tools/dance/gemx/keypoints/upload_T_F-B7fyTlc_63-75
  V6='--hip-roll-cost 20 --chest-roll-source pelvis --chest-roll-cost 5 --chest-roll-gain -2.0'
  L='--range-margin-fraction 0 --no-com-wheels --arm-frame heading'
  G1: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/dance/retarget_dance.py --keypoints $K.npz --output OUT.npz $V6 $L
  G2: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/dance/retarget_dance.py --keypoints $K.npz --output OUT.npz $V6 --no-torque-limit $L
  G3: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/dance/retarget_dance.py \
          --keypoints tests/data/retarget_golden/G3_keypoints.npz --output OUT.npz $L
  G4: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tools/dance/retarget_dance.py --keypoints ${K}_rot.npz --output OUT.npz \
          --base-yaw follow --hand-frame joint $L

How these files were made
-------------------------
'tests/golden_retarget.py write' runs retarget_dance.main in process and wraps its module-level write_motion to keep
the float64 arrays. The a9b48d1 main() took no argv, so G1-G3 were written through a scratch shim that set sys.argv
and called that main() (session scratchpad only, not kept). G4 was added after the review the same day: written with
'write G4' from the seam code (build_parser(), main(argv) -> int), then the a9b48d1 code reproduced it bit for bit
through the same shim. With the seam, 'check' and the slow tests reproduce all four bit for bit.

Pass rule (golden_retarget.differences)
---------------------------------------
* every array except metadata: same dtype, shape and np.array_equal (float32 motion arrays and the *_f64 arrays);
* metadata JSON: every entry of the golden's present with the same value, except where the files were
  ('keypoints', 'args.keypoints', 'args.output'); 'args.urdf' and 'torque_limit.gear_ratings_urdf' (absolute paths
  inside the checkout) need the same file name only, so a worktree or a moved checkout passes; entries a newer
  retargeter adds are allowed (keys only appended). A package that changes a metadata value on purpose (e.g. a
  feasibility number of motion_io) names that entry.
* G3 runs from G3_keypoints.npz; 'check G3' and a unit test also compare that file with today's dancer_keypoints()
  (a fixture change is reported as such, not as a retargeter change: the synthetic runs R0/F regenerate it).

Results 2026-12-01 (offline numerics only: no Isaac Sim, no robot)
------------------------------------------------------------------
* run time: G1 11.2 s, G2 11.1 s, G4 11.4 s (1311 frames each), G3 3.9 s (251 frames); exit code 0 for all.
* G4: 0 infeasible IK steps, min link distance 0.0399 m, hand frame 'joint' used, support warning -21.24 cm
  (1.6 s outside, follow mode; 1.61 s since the S4 end-frame rule), peak base wz 2.735 rad/s and 12.0 rad/s^2.
* determinism: a second run of the a9b48d1 code, and two runs of the seam code, equal G1-G3 bit for bit; G4 was
  reproduced by the a9b48d1 code and by a second seam run.
* G2 vs logs/dance_videos/upload_63-77/torque_limit/off.npz (2026-11-28): dof_positions equal bit for bit, and so
  are all other arrays. The metadata differs only in (a) the text of the 3-value options, '[20.0, 80.0, 80.0]' there
  (given on the command line) against '(20.0, 80.0, 80.0)' here (the default tuple), same for braking,
  base_velocity, base_acceleration; (b) feasibility.drive_torque_over_current_limit right_arm_3 1.804 -> 1.071 and
  left_arm_3 1.733 -> 1.03, a motion_io table change after 11-28, not a retargeter change.
* G1 vs torque_limit/m15.npz (2026-11-28, torque limit margin 0.15): not equal (dof_positions up to 0.57 rad apart
  on torso_2); m15 was made by an earlier version of the in-IK torque limit. G1 is today's code.
* environment: Python 3.12.15, numpy 2.5.4 (scipy-openblas 0.3.34), scipy 1.17.0, pin 3.9.0, pin-pink 3.3.0,
  daqp 0.8.5, coal 3.0.2, AMD Ryzen Threadripper PRO 5995WX. Other library versions, BLAS builds or CPUs may move
  the last bits: there, rewrite all four goldens with 'tests/golden_retarget.py write' at the S4 commit (at the S0
  commit they come out as the S0 files, which the S4 code reports as moved: G1 and G4 in their arrays, G2 and G3 in
  their feasibility metadata only), then compare.
* sha256 (identification only) of the S0 files: G1 4ad9acbb..., G2 9feefdc2..., G3 d62220fc..., G3_keypoints
  6c9d8979..., G4 354f3bd2... (G1, G2 and G4 were rewritten in S4, below).

Rewrites
--------
2026-12-01, plan step S4 (package motion-check-4): G1, G2 and G4 rewritten; G3 and G3_keypoints.npz unchanged.
* Reason: the arm_6 drive data the retargeter's torque limit (JointTorqueLimit) and motion_io.check_motion read now
  comes from src/rby1_lab/assets/rby1_drive_data.py in the units of the corrected core torque constant 0.0414 N*m/A
  (user decision 2026-12-01): rotor inertia 0.303734 -> 0.150 kg*m^2, Coulomb 4.03049 -> 1.99 N*m, viscous
  3.13564 -> 1.55 N*m*s/rad (motion_io.DRIVE_ROTOR_INERTIA / DRIVE_FRICTION, key 'arm_6'). No other table value moved.
* Proof that nothing else moved them: a scratch run that set those three arm_wrist_roll entries of rby1_drive_data
  back to the old values before motion_io was imported, then ran 'golden_retarget.py check', reproduced all four S0
  goldens bit for bit, metadata included (exit 0).
* With the new values ('check' before the rewrite):
  - G1, G4 (torque limit on): arrays moved, base pose unchanged. Largest joint change, joint_pos_f64: G1 right_arm_6
    4.2e-3, right_arm_2 1.8e-3, left_arm_2 1.1e-3, left_arm_6 1.05e-3 rad; G4 left_arm_6 2.0e-3, right_arm_6 1.8e-3,
    right_arm_2 9.2e-4 rad. Metadata: feasibility.drive_torque_over_current_limit loses right/left_arm_6 (G1 0.88 /
    0.885, G4 0.881 / 0.886, now 0.458 / 0.452 and 0.458 / 0.457, below the six listed). Every other metadata entry
    that changed ('args.output' aside), S0 -> S4:
      G1: drive_torque_over_current_limit left_arm_0 0.989 -> 0.99, right_arm_0 enters 0.812, right_arm_2 enters
          0.785; torque.peak_n_m left_arm_0 95.8 -> 96.0, left_arm_1 60.2 -> 60.1; torque.peak_over_momentary_rating
          left_arm_0 0.871 -> 0.873, left_arm_3 0.818 -> 0.819; torque_ratio_p999 left_arm_0 0.777 -> 0.779,
          left_arm_3 0.789 -> 0.79.
      G4: drive_torque_over_current_limit left_arm_2 enters 0.735, torso_0 enters 0.72; min_limit_margin_rad
          right_arm_6 2.532 -> 2.5321; torque.peak_n_m left_arm_0 67.0 -> 66.8, left_arm_1 52.4 -> 52.7;
          torque.peak_over_momentary_rating left_arm_0 0.609 -> 0.607, left_arm_1 0.476 -> 0.479; torque_ratio_p999
          left_arm_0 0.489 -> 0.488, left_arm_1 0.464 -> 0.467.
      (all under 'feasibility.'; listed with a flattening diff of the two metadata JSONs)
  - G2 (--no-torque-limit): every array bit for bit equal (checked with np.array_equal against the S0 file after the
    rewrite); only metadata feasibility.drive_torque_over_current_limit moved: right_arm_6 0.925 and left_arm_6 0.913
    (now 0.458 / 0.452) leave the six listed, right_arm_0 0.823 and right_arm_2 0.789 enter.
  - G3 (synthetic dancer): equal, metadata included; the synthetic arms never bring arm_6 near its drive limit.
* Written with: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py write G1 G2 G4
  (G1 12.3 s, G2 12.1 s, G4 12.2 s, 1311 frames each, exit code 0). The slow tests pass on the rewritten files.
* sha256 (identification only): G1 03d47fe8..., G2 c9e9ccf7..., G3 d62220fc..., G3_keypoints 6c9d8979...,
  G4 06ec9efc...

2026-12-01, plan step S4 (packages motion-check-3 + torque-limit decision steps 1-2, motion-check-5): G3 and G4
metadata rewritten; every array of all four goldens unchanged; G1, G2 and G3_keypoints.npz untouched.
* Reason: motion_io now keeps the full acceleration in the first and last two frames (three-point one-sided end
  velocities, the acceleration held from the neighbouring frame: a[0] = a[1], a[-1] = a[-2]) in _floating_motion,
  drive_torques and the acceleration of check_motion; before, those frames counted 0.5 and 0.75 of it. The drive
  torque formula moved into motion_io.drive_torque, which JointTorqueLimit calls in the same operand order.
* Arrays: G1-G4 reproduce bit for bit ('golden_retarget.py check' before the rewrite: no array line), so the in-IK
  torque limit with the shared formula gives the same joint positions; every array of the rewritten G3 and G4 is
  np.array_equal (same dtype and shape) to the file it replaced.
* Where the numbers come from: recomputed from each golden's joint_pos_f64/base_pose_f64 with the old and the new
  motion_io, link and drive torques differ only at frames 0, 1, T-2 and T-1 (T = 1311; 251 for G3), the ZMP only in
  the first two and the last two windows. Metadata entries that moved (all under 'feasibility.'):
    G3: drive_torque_over_current_limit left_arm_0 0.298 -> 0.344; peak_joint_acceleration_rad_s2 8.72 -> 12.95;
        torque.peak_n_m left_arm_0 22.8 -> 25.0, torso_1 151.1 -> 149.3, torso_3 32.7 -> 32.5;
        torque.peak_over_momentary_rating left_arm_0 0.207 -> 0.227, torso_1 0.234 -> 0.231, torso_3 0.141 -> 0.14;
        torque_ratio_p999 left_arm_0 0.206 -> 0.227, torso_1 0.233 -> 0.23 (the synthetic dancer starts in mid-swing).
    G4: support.outside_support_s 1.6 -> 1.61; torque.time_above_repeated_rating_s torso_0 0.18 -> 0.2.
    G1, G2: no number moved (their peaks are inside the clip).
  Added entry (allowed by the pass rule, so G1 and G2 were not rewritten for it): limits.core_limits_applied (true).
* Written with a scratch copy of 'golden_retarget.py write' that skips the G3_keypoints.npz rewrite and refuses to
  replace a golden whose arrays moved (G3 3.8 s, G4 10.5 s, exit code 0). 'golden_retarget.py check' then gives exit
  code 0 for all four.
* sha256 (identification only): G1 03d47fe8..., G2 c9e9ccf7..., G3 6e02c0d0..., G3_keypoints 6c9d8979...,
  G4 c5d09c55...

2026-12-01, plan step S4 (package retarget-6): no golden rewritten; the golden runs pass a legacy switch.
* Change: the retargeter's new --range-margin-fraction (default 0.025) keeps each joint max(--limit-margin,
  0.025 x its range) from both ends, the 95 % range the dance task (soft_joint_pos_limit_factor) and the runtime
  (DanceSafetyConfig.joint_limit_factor) clamp to; 0 is the old 0.05 rad on every joint. tests/golden_retarget.py now
  appends LEGACY_ARGUMENTS ('--range-margin-fraction 0') to every golden's arguments, and so does the synthetic run R0.
  The shared helpers moved to motion_io (limit_base_path, READY, DANCE_STANCE, REFERENCE_BASE_VELOCITY/ACCELERATION,
  GRAVITY), old import paths kept.
* Check: 'golden_retarget.py check' exit code 0, all four equal, arrays and metadata (new metadata entry
  args.range_margin_fraction '0.0' only, allowed by the pass rule); files unchanged (sha256 as above).
* What the default does with the crisp_v6 arguments (G1 and G2 arguments without the legacy switch, scratch runs,
  exit code 0, ~11 s each): with 0.05 rad alone right_arm_1 left the 95 % range by up to 0.0290 rad (1.73-1.91 s,
  6.49-6.56 s, 6.64-7.13 s; 0.77 s in all), left_arm_1 by 0.0194 (6.68-7.13 s, 0.46 s) and right_arm_3 by 0.0159
  (5.85-6.17 s, 0.33 s), the numbers the 2026-11-29 review got on the shipped crisp_v6. With the default no joint is
  outside it (float64 output; the float32 file rounds by up to 1.1e-7 rad); right_arm_1 and left_arm_1 ride its edge
  for 0.55 s and 0.38 s. Base pose bit for bit equal. Largest joint changes (G1; G2 the same to 1e-4): right_arm_2
  0.114 rad (6.94 s, it makes up for the cut right_arm_1), left_arm_2 0.051, right_arm_1 0.029, right_arm_3 0.029,
  left_arm_3 0.024, left_arm_1 0.019, right_arm_6 0.014, right_arm_0 0.014, left_arm_6 0.012, the other arm joints
  <= 0.007, every torso and head joint <= 0.0012; 1082 of 1311 frames
  move by more than 1e-4 rad (from 0.59 s on). Metadata, G1: min_limit_margin_rad right_arm_1 0.05 -> 0.079,
  right_arm_3 0.05 -> 0.0659, left_arm_1 0.0596 -> 0.079; drive_torque_over_current_limit right_arm_2 0.785 -> 0.815,
  left_arm_0 0.99 -> 0.993; support min margin -3.41 -> -3.02 cm (now at 10.77 s); arm target errors within 0.001 m;
  min_link_distance_m (0.0398), infeasible_ik_steps (0) and torque_limit_relaxed_steps (0) unchanged. G2:
  drive_torque_over_current_limit right_arm_2 0.789 -> 0.889, the others within 0.002.
* Later steps: a check against a file made before S4 (PLAN.md S6 '--no-torque-shaping' bit for bit equal to
  torque_limit/off.npz) must pass '--range-margin-fraction 0' too; the S6 shaping criteria (prototype ratio 0.840,
  3.98 cm) were measured on the 0.05 rad margin and need either that switch or a new measurement. A check of a new
  reference against the 95 % soft limit needs a tolerance of about 1e-6 rad (motion_io.JOINT_RANGE_MARGIN_FRACTION).

Keep this folder until retarget-8 is done (the plan compares the later main() split with these goldens).

2026-12-01, plan step S6 (packages retarget-5, retarget-7, retarget-3 with the torque-limit decision's step 6,
retarget-4): all four rewritten. G2 and G3: metadata only, every array np.array_equal (dtype and shape too) to the file
it replaced. G1 and G4: arrays moved by the torque limit's base-acceleration index alone. G3_keypoints.npz untouched
(same sha256 after 'write').
* Reasons:
  - retarget-3 / torque decision step 6: JointTorqueLimit takes the base acceleration of the frame the step starts
    from, base_acceleration_b[max(k - 1, 0)] (was [k]). Moves every run with the torque limit on and a base that
    accelerates: G1 and G4. G3's base stands still (zero acceleration), G2 has no torque limit.
  - retarget-3: JointMotionLimit lets braking win at both position limits (before, at the lower one the acceleration
    bound won). Identical wherever the braking and acceleration boxes meet: 0 steps of G1-G4 have such a conflict, so
    it moves none of them (see the proof).
  - retarget-5: wrist_target_error_m and arm_target_error_m count only the frames that have an arm target of their
    own (frame 0 and frames arm_lead.. onward; arm_lead 9 at --arm-task-gain 0.1): 8 frames fewer, a new 'frames'
    entry (1303 of 1311; 243 of 251 for G3). Metadata only.
  - New metadata keys only (allowed by the pass rule): args.com_wheels, args.strict, com_includes_wheels,
    barrier_dropped_steps/_at_s, torque_limit_relaxed_at_s, motion_limit_conflict_steps, motion_limit_braking_steps,
    motion_limit_conflict_peak, min_link_distance_at_s, closest_link_pair, self_collision, torque_limit,
    retarget_revision (2). The fallback order of an infeasible IK step changed too (torque limit relaxed before the
    collision barrier is dropped), but G1-G4 have 0 infeasible steps, so it moves nothing here.
* Proof that only the base-acceleration index moved arrays: a scratch copy of the S6 retarget_dance.py with exactly
  two lines reverted (the base-acceleration index back to [k]; the three pre-S6 lines of the JointMotionLimit box
  back in place of the symmetric rule), run through golden_retarget.run_retarget against the S4/S5 goldens: every
  array of G1-G4 bit for bit equal; metadata differed only in the error statistics above (and added keys). With only
  the index reverted (symmetric braking kept) G1 and G4 arrays were bit for bit equal as well.
* Error statistics before -> after on unchanged arrays (G2; G1 the same under the reverted index): wrist p95
  0.1992 -> 0.1997, right elbow mean 0.0475 -> 0.0474 (G2 only), right wrist mean 0.0811 -> 0.0807 (G1 0.081 ->
  0.0807), left elbow mean 0.0428 -> 0.0429, left wrist mean 0.0809 -> 0.0812, worst seconds unchanged. G3: wrist mean
  0.0088 -> 0.0073, p95 0.0175 -> 0.0155, worst seconds 0.0072/0.0132 -> 0.0055-0.0066/0.0108-0.0112 (the synthetic
  dancer's first frames start in mid-swing).
* Base-acceleration index, S5 -> S6 arrays (joint_pos_f64, base pose bit for bit equal): G1 torso_2 3.5e-3 rad,
  torso_1 2.2e-3, torso_3 1.5e-3 (at 0.55-0.67 s), left_arm_0 2.0e-4, others <= 1.1e-4; 296 of 1311 frames move
  more than 1e-4 rad. G4 right_arm_3 2.1e-4, others <= 8.7e-5; 105 frames more than 1e-4 rad. Metadata that moved
  besides the error statistics (all under 'feasibility.'):
    G1: drive_torque_over_current_limit left_arm_0 0.99 -> 0.989; torque.peak_over_momentary_rating left_arm_0
        0.873 -> 0.872, left_arm_3 0.819 -> 0.818; torque.peak_n_m left_arm_0 96.0 -> 95.9, right_arm_3 45.6 -> 45.7;
        torque_ratio_p999 left_arm_0 0.779 -> 0.778, left_arm_3 0.79 -> 0.789; peak_speed_ratio torso_1 0.715 ->
        0.712; min_limit_margin_rad torso_3 0.4429 -> 0.443. right_arm_3 stays at 1.015 of its drive limit
        (post-check), the motion still fails torque_ratings.
    G4: drive_torque_over_current_limit right_arm_3 0.934 -> 0.935, left_arm_3 0.902 -> 0.901, right_arm_2 0.817 ->
        0.816; torque.peak_over_momentary_rating right_arm_3 0.703 -> 0.704; torque.peak_n_m torso_0 419.8 -> 419.9.
  (listed with a flattening diff of the two metadata JSONs; the S5 feasibility keys these files lacked are added)
* Written with: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py write (G1 10.8 s, G2 10.8 s,
  G3 3.8 s, G4 10.9 s, exit code 0). Then 'golden_retarget.py check' exit 0 and the slow tests pass (16).
* sha256 (identification only): G1 e73a6beb..., G2 b371de62..., G3 0a1bcb06..., G3_keypoints 6c9d8979...,
  G4 3a243647...

2026-12-01, plan step S6 (package retarget-2): no golden rewritten; the golden runs pass one more legacy switch.
* Change: new option --arm-frame {chest,heading}, default chest (owner decision 2026-12-01). chest: the dancer's arm
  segments relative to her chest are set relative to the robot's chest, so the arms turn with the torso twist
  (torso_5); heading: the segments in her heading frame, the arithmetic of the motions up to crisp_v6 (same code path:
  the chest rotation turned by the twist). New metadata arm_frame (a file without it was made with heading) and
  arm_direction_error_deg {right,left}{upper_arm,forearm}{mean,worst_second,turned{mean,frames}}: the angle between
  the robot's segment in its chest frame and hers in her chest frame at the same frame, over every frame and (turned)
  over the frames whose clipped twist is 10 degrees or more (retarget_dance.TURNED_TWIST_DEG; mean null without
  one), the same for both choices. The dancer's segments are computed once before the IK loop instead of 8
  local_arm() calls per step (same values). tests/golden_retarget.py LEGACY_ARGUMENTS gains '--arm-frame heading';
  so does the synthetic run F of the tests, whose pinned frames are a9b48d1's (with chest its arms move up to
  2.1e-3 rad at the pinned frames: the base's lag). The goldens therefore do not run the chest default: the tests pin
  frames 0, 125 and the last of the synthetic run A30 (her 30-degree turn, --arm-frame chest; PINNED_FRAMES, 1e-4
  rad) as written by this step, so a change of the chest mapping shows there.
* Check: 'golden_retarget.py check' exit 0, all four equal, arrays and metadata (added entries only: args.arm_frame,
  arm_frame, arm_direction_error_deg); files unchanged. G1's new entry: right upper_arm 9.77 / worst second 24.24 /
  turned 13.16 (499 frames), forearm 17.61 / 35.88 / 26.99; left 8.89 / 23.91 / 15.39, 15.7 / 33.14 / 24.85
  degrees.
* What the default does with the crisp_v6 arguments (63-75 clip, base fixed; scratch runs, exit code 0, ~10 s each;
  A = G1's arguments with --arm-frame chest against G1, B = the crisp_v6 arguments with today's other defaults, chest
  against heading):
  - the twist torso_5 takes up: up to 43.5 degrees, at least 10 degrees in 499 of 1311 frames, 20 in 369.
  - A, joints (heading -> chest, largest change): right_arm_2 41.4, left_arm_0 36.0, left_arm_2 35.6, right_arm_1
    31.1, right_arm_0 28.2, left_arm_1 19.2 degrees, arm rms 6.16; torso_2 2.93, torso_3 2.77, head_0 0.85, torso_5
    0.84, torso_1 0.72, the rest <= 0.2 degrees; base pose bit for bit equal. Every frame moves (the clip starts
    turned).
  - A, arm direction error in the chest frame, frames turned 10 degrees or more (metadata turned, 499 frames), mean
    (heading -> chest): right upper arm 13.16 -> 7.97, right forearm 26.99 -> 23.80, left upper arm 15.39 -> 7.44,
    left forearm 24.85 -> 19.84; over every frame 9.77 -> 6.90, 17.61 -> 15.79, 8.89 -> 5.56, 15.70 -> 13.54, worst
    second 24.24 -> 18.07, 35.88 -> 33.22, 23.91 -> 10.41, 33.14 -> 26.53. What chest leaves is not the twist (its
    arm targets are her segments in the chest frame); the rest is arm position tracking, not isolated further (cf.
    docs/dance_pipeline.md, the hand-direction review: the forearm 17-19 degrees off hers from position tracking).
  - A, drive torque over the current-limit torque (motion_io.torque_ratios): left_arm_0 post-check 0.989 -> 0.753,
    one-step 1.048 -> 0.923 (gear 0.872 -> 0.630); right_arm_3 post-check 1.015 -> 1.008 (still the joint that fails
    torque_ratings), one-step 1.030 -> 1.024. New: left_arm_1 one-step 0.723 -> 1.186 at 2.18 s (post-check 0.633 ->
    0.674, one-step gear 0.685 -> 0.977), where the twist swings from -24.7 to +12.5 degrees in 0.21 s and the arms
    now swing with the chest. Verdict the same: failed torque_ratings, warnings torque_margin and runtime_range.
  - A, clearance: minimum 0.0398 m (torso_5-right_arm_5, 2.00 s) -> 0.0400 m (torso_4-right_arm_5, 10.53 s); frames
    below 0.05 m (deploy/tools/check_motion_clearance.py --threshold 0.05) 395 -> 219; the default gate (0.038 m)
    passes both. Wrist target error mean 0.081 -> 0.0776 m, p95 0.1997 -> 0.1843; support minimum -3.41 -> -3.35 cm,
    outside 0.18 -> 0.12 s; 0 infeasible IK steps, 0 dropped barrier steps in both.
  - B, the same picture: direction errors within 0.05 degrees of A's, joint changes within 0.5 degrees (right_arm_2
    41.7); left_arm_0 post-check 0.991 -> 0.753, one-step 1.051 -> 0.921; left_arm_1 one-step 0.734 -> 1.186;
    right_arm_3 1.015 -> 1.008 / 1.030 -> 1.024; clearance 0.0398 -> 0.0400 m, frames below 0.05 m 410 -> 240; the
    verdict keeps failed torque_ratings and warning torque_margin (no runtime_range with the default range margin).
  Offline numerics only (no Isaac Sim, no robot). The look, the arm_3 current and the gripper-to-chest distance under
  the robot's arm_3 lag are unverified until training and a robot run.

2026-12-15, joint ranges of core v0.12.0: G1-G4 rewritten, metadata only; G3_keypoints.npz unchanged.
* Reason: urdf/core_joint_limits.json now follows the core built with rby1-sdk v0.10.2 (core v0.12.0), which has the
  reference URDF's ranges, so motion_io no longer narrows torso_5 (+-135 -> +-170 deg), left_arm_6 and right_arm_6
  (+-155 -> +-170 deg), head_0 (+-90 -> +-170 deg) and head_1 (+-90 -> +-120 deg).
* What moved: metadata feasibility.min_limit_margin_rad of those five joints in each golden (e.g. G1 torso_5
  1.3275 -> 1.9384 rad). Every array is bit for bit the one before ('check' before the rewrite listed these 20
  entries and nothing else).
* Written with: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py write; 'check' exit 0 after it.
  Offline numerics only (no Isaac Sim, no robot).
