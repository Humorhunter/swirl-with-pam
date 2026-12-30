# Execution plan and evidence gates

Last updated: 2026-12-29. This supersedes the 2026-12-26 snapshot.

Current position: the formulation, engineering framework, canonical data stages, nine locked
role-SFT checkpoints, supervised role diagnostics, and the frozen v3 G2 recovery audit are
available. Initial and v1/v2 FDM reward audits failed Gate G2, but the fresh frozen v3
schema-valid, CE-anchored ordinal triplet protocol passes all common and nested checks in
all three seeds. PAM plan ranking is complete as a supervised diagnostic (E15), while IDM
role evaluation remains cap-128 truncated. Under the frozen G4 revision-2 protocol, nine
three-body GRPO arm-seed jobs were launched on 2026-12-28; all nine completed all 450
optimizer steps with return code 0 by 2026-12-30T02:15:10Z (4,050/4,050, no reported
error/OOM). The validation-only queue for 39 stages and 21 gate-required artifacts verified
the final checkpoints and started its first stage at 02:15:30Z; no validation result exists
yet, and no closed-loop, locked-test, or physical claim is supported (E24/E26/E27).

## 0. Freeze rules

- Every numeric claim must trace to `docs/PAPER/EVIDENCE_LEDGER.md`.
- Primary protocol remains `(C,N)=(3,2)`, seeds 42--44. Do not silently change data, seeds,
  tokenizer, decoder offset, metrics, or truncation limits after inspecting validation.
- Development and selection use `train`/`val` only. Keep `id_test`/`ood_test` untouched until
  the final freeze manifest and explicit `--allow-test`; locked test is evaluated once.
- G2 passes under the frozen v3 protocol (E23); v1/v2 remain failed. G4 revision-2 is the
  separately frozen, pre-registered protocol for the current three-body GRPO run (E24); do not
  adjust it mid-run or describe role-SFT/reward-gate/interim training telemetry as a positive
  PAM/three-body result.
- H4 physical-state claims remain blocked until independent physical labels and RGB/timing
  alignment pass; token validity, plan NLL, and teacher-forced accuracy are not physical truth.
- Do not modify `/DATA/DATANAS1/wangh`; write only under the repository-local outputs/remote
  work directories, never shared raw data or other users' artifacts. Do not kill unrelated
  processes.
- Current compute is not the main blocker: 8x80 GiB GPUs and ample repo-local storage are
  available. Bound concurrency (currently two evaluation jobs), record peak memory/disk, and
  do not start a new arm while a pre-registered gate is failed.
- Do not read unreadable October/November directories or infer their results.

## 1. Gate status (not a promise of passage)

### G0. Reproducibility and engineering integrity — PASS

- Local suite: 241 passed, 3 environment warnings (E24; earlier counts in E18/E21/E23); includes merge-shard identity/order
  and missing-parent tests. Keep `py_compile`, shell syntax, CLI help, and targeted tests
  green after any code change.
- Primary `c3n2` tokenized data stage and all sensitivity data grids (`c1n2`, `c2n2`, `c3n3`)
  pass schema/split/VQ audits (E12, E16); all have 12/12 task-split datasets and zero invalid
  samples or split overlaps.
- Canonical prompts, future-frame labels, `<eoi>` accounting, split guards, reward/reference
  separation, role-init checks, and locked test config exist and are tested. No test-split
  model-selection run has occurred.
- G0 establishes readiness only; it is not evidence for H1--H4.

### G1. Loss-versus-rollout dissociation — POSITIVE WORDING FAILS (diagnostic retained)

- Teacher-forced CE and free-running motion metrics must be reported side by side with
  RAW/VQ copy controls and trajectory-level paired intervals (E1--E4).
- The motion-gain gate fails (`NO_CLEAR_MOTION_GAIN`); the diagnostic claim that fit can hide
  copy collapse remains scoped to those Dominoes pilots.

### G2. Action-conditioned FDM reward validity — PASS under v3 (E23); initial/v1/v2 FAIL (E11, E14, E21, E22)

- Required: on held-out validation transitions, frozen FDM reward scores true plans above
  copy/no-op, shuffled, and length-matched controls; score should satisfy the declared
  perturbation ordering (true > perturb_1 > perturb_2); variance is nonzero; reward model,
  policy, and KL reference are distinct checkpoints; all checks are trajectory-paired.
- Observed after supervised FDM training: all three seeds return `passed=false`. Seed 42/43/44
  true-minus-copy deltas are `+0.000244/-0.000015/+0.000168`; true-minus-shuffled,
  true-minus-length-matched, and perturbation ordering fail pre-registered checks. The result
  is not repaired by SFT. No PAM reward GRPO/three-body run is authorized.
- **Historical frozen recovery protocol v1 (2026-12-27; executed as declared; FAILED in E21):**
  1. `docs/PAPER/G2_RECOVERY_PROTOCOL.json` (local sha256
     `ba8a0d3c29875a172efaa7cf6139e720827c6fddbdec3d58bb2accf0beaa3a41`) was frozen at
     `2026-12-27T04:16:20Z` before any recovery model scoring/training. It excludes all old
     E11/E14 transitions/runs and selects 128 disjoint validation transitions (120 runs;
     seed `20261227`, selected-ID hash
     `50d3c3a35817ecef8b5d6a91d79878463442d31b1c3d31a72d00659db9c642a6`).
  2. Legacy perturbation naming was a real protocol defect: old `perturb_1` and
     `perturb_2` each corrupted only one of two actions (last vs first). The frozen primary
     gate uses nested perturbations: `perturb_1` = last future action -> `no change`,
     `perturb_2` = last two -> `no change`. Legacy is reported only as a separately labelled
     secondary summary on the same subset and is not used for tuning or override.
  3. The single declared intervention is action-contrastive auxiliary FDM training
     initialized from existing `sft_fdm_s{42,43,44}/final`: 792 optimizer steps, world 8,
     per-rank micro-batch 1, grad accum 2, lr `2e-5`, weight decay `0.01`, warmup `0.03`,
     max grad norm `1.0`, max length `8192`, contrastive weight `1.0`, margin `0.03`, fixed
     budget/no early stopping. All three seeds must independently pass the original G2
     criteria with paired cluster-bootstrap 95% CIs excluding zero and nested perturbation
     ordering on the frozen subset.
  4. Full train-only paired dataset: 50,688 rows (25,344 pairs), max length 6,786, 0 bad
     pairs. Eight-rank smoke initially caught non-contiguous pair sharding and an
     accumulation-boundary ordering bug; both were fixed, then 2-step smoke exited 0.
  5. Full training completed for seeds 42--44 (last finished 06:05:31 UTC); primary nested
     audit on the frozen 128-transition subset: seed 42 **PASS**, seed 43 **PASS**, seed 44
     **FAIL** only on strict nested `perturb_1 > perturb_2` (`-0.765091` vs `-0.764870`,
     difference `-0.000221`). All other seed-44 checks and all checks for seeds 42/43 pass,
     with paired 95% CIs excluding zero; see E21 table. Because the pre-registered rule
     requires all three seeds to pass independently, v1 **failed**; v2 also failed on fresh
     runs with schema-valid controls (E22). A fresh frozen v3 protocol (E23) using a
     CE-anchored ordinal triplet objective then passed all common and nested checks in all
     three seeds (256/256 nested-order wins per seed), so **Gate G2 passes under v3**.
     v1/v2 remain failed; after this pass, the frozen G4 protocol launched the current
     three-body GRPO arms (E24).

### G3. Closed-loop PAM -> FDM — NOT RUN

- Current PAM evidence is teacher-forced ranking only (E15); no PAM-generated plan has been
  rolled through an FDM into pixels. The cancelled role-evaluation queue's FDM stage used
  `plan_mode=copy` and was a baseline, not PAM-to-FDM closed-loop evaluation.
- A **diagnostic** closed-loop check using frozen SFT PAM/FDM checkpoints is still permitted
  only with a frozen prompt/generation plan, true/copy/no-plan controls, fixed generation
  seeds, and validation-only evaluation. It must report action accuracy, generated-frame
  fidelity, copy/background controls, and a pre-registered motion
  endpoint; it cannot be promoted to H3 until G2 and G4 are satisfied.
- The final locked test rollout is run once only after protocol/freeze manifest.

### G4. Three-body versus matched ablations — NEAR-COMPLETE UNDER FROZEN REV2; NO EVALUATION YET

- Frozen G4 revision-2 (`docs/PAPER/G4_THREE_BODY_V3_PROTOCOL.json`, 2026-12-28T08:22:11Z)
  launched `two_body`, `no_pam_reward`, and `full` across seeds 42--44 with 450 optimizer
  steps each (nine jobs), after G2 passed under v3. At 2026-12-30T02:15:10Z all nine jobs
  are training-complete (4,050/4,050, return code 0), with no reported error/OOM (E27). The
  validation-only queue (39 eval stages; 21 gate-required artifacts) verified all final
  checkpoints and started `eval_pam_full_s42` at 02:15:30Z; 1 stage was running and 38 were
  pending at the 02:15:43Z snapshot, gate pending, no validation result. Validation scoring
  has begun, so the protocol's post-freeze rule now applies: do not change hyperparameters,
  reward definitions, seeds, role initializations, evaluation seeds, `max_new_tokens`, or
  metrics. Failed stages may only be retried with identical config/seed/initialization.
- Still unrun: FDM-only, IDM-only, copy/shuffled-plan model controls, and C/N sensitivity
  training. Sensitivity-grid data are staged and audited (E16), so no C/N robustness claim
  can be made.
- Three seeds with matched budget, distinct frozen role checkpoints, checkpoint cleanup, and
  trajectory-cluster intervals are required. All nine jobs have completed training and
  validation evaluation has started, but no validation result exists; do not convert
  training completion, the reward-gate pass, or interim telemetry into a GRPO/three-body
  result.

## 2. Revised execution order

1. **Historical role-evaluation queue (cancelled 2026-12-27):** IDM seeds 43/44 finished
   and merged before cancellation: 12,672 records each, teacher NLL `0.100435/0.100007`,
   format validity `1.0`, tracked to SwanLab as `5guftagt`/`kzpkm4gw`; free-run outputs
   remain capped at 128 tokens vs mean target length 227.68 and are truncation-censored.
   The pending FDM 42--44 stages and the queued corrected-IDM-256/closed-loop supervisor
   were intentionally cancelled without running so GPUs could execute the frozen G2 recovery
   intervention. Do not restart them automatically or report them as completed.
2. **Correct evaluator protocol (not executed after cancellation):** validation action-plan
   targets have max length 241, so a 256-token cap covers all targets; `generate_frames`
   fixes FDM frame length independently at `gen_len*(1024+1)`. Old IDM artifacts remain
   labelled 128-cap truncated diagnostics; no corrected-IDM-256 result exists.
3. **Frozen G2 recovery v1/v2 audits (failed; E21/E22):** v1 seeds 42/43 passed while seed 44
   failed strict nested ordering by 0.000221; v2 with schema-valid static JSON controls
   passed nested checks in only 1/3 seeds. Both remain failed and unchanged.
4. **Frozen G2 v3 audit (passed 2026-12-28; E23):** a fresh protocol with schema-valid static
   JSON controls and a CE-anchored ordinal triplet objective passed all common and nested
   checks in all three seeds (256/256 nested-order wins per seed), so **G2 passes under v3**.
5. **G4 three-body GRPO arms (training complete; validation started; E24/E27):** after G2
   passed under v3, the frozen G4 revision-2 protocol launched nine matched-budget jobs
   (`two_body`, `no_pam_reward`, `full` x seeds 42--44, 450 steps each) at
   2026-12-28T08:22:35Z. By 2026-12-30T02:15:10Z all nine jobs are complete with return code 0
   (4,050/4,050 optimizer steps, no error/OOM); the validation-only queue verified final
   checkpoints and started at 02:15:30Z, with gate pending and no validation result yet.
   H2--H4 remain pending; do not fill a positive three-body table from training completion,
   the gate pass, or interim telemetry.
6. C/N sensitivity training remains a lower priority after the primary G2/primary-arm path;
   data audits are ready but are not results.

## 3. What remains for the complete paper

- **Completed:** mathematical formulation (C1--C3 derivations), reproducibility/code, primary
  and grid data audits, nine role-SFT checkpoints, PAM ranking across seeds (E15), IDM
  seeds 42--44 merged cap-128 diagnostics (E17/E19), failed original reward audits
  (E11/E14), and the frozen G2 recovery audits (E20/E21, E22) plus the passing v3 protocol
  and audit (E23; 3/3 seeds pass all common and nested checks).
- **Missing for full empirical claims:** completed validation evaluation and gate report for
  the G4 arms (E27 has all 9/9 training-complete and validation running, with no result at
  its 02:15Z snapshot); complete FDM role evaluation
  and corrected IDM diagnostics remain unexecuted; evaluated ablations (H2--H4),
  closed-loop PAM-to-FDM outcomes and locked test (H3), verified physical labels (H4), and
  final compute accounting/figures remain missing.
- **Paper status:** full manuscript and workshop copy report the method, completed
  diagnostics, failed initial/v1/v2 reward audits, the passing v3 G2 audit, completed G4
  training, and the starting validation-only evaluation (E24/E27); no positive
  PAM/three-body claim is made. The
  workshop copy compiled at 6 pages total (4-page main body plus references/appendix) on
  2026-12-29; keep the 4-page main-content limit after edits.

## 4. Resource and logging policy

- Check `nvidia-smi`/disk before starting work; preserve telemetry; allow at most two
  concurrent role-eval stages on the 8-GPU node unless a measured plan says otherwise.
- Write all outputs under `/data/swirl-with-pam/repo/outputs/paper_pam/` (or repository-local
  mirror), logs under `/data/swirl-with-pam/logs/`, temporary shards under
  `/data/swirl-with-pam/tmp/`; avoid `/tmp` and `/` for large artifacts.
- Use `/dev/shm/tmp` for local pytest temporary files and keep remote supervisor/tracker
  scripts synced for reproducibility.
