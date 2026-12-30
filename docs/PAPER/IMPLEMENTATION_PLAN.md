# Implementation plan: verified PAM and three-body experiments

Status: **partially executed; Gate G2 PASSED under v3 (2026-12-28); G4 rev2 training
complete and validation evaluation started (2026-12-30)**. Data staging/audits,
engineering tests, reward audits, nine role-SFT checkpoints, frozen v3 CE-anchored ordinal
triplet recovery training/audit (3 seeds), PAM role diagnostics, and IDM role diagnostics
are complete; G4 launched nine three-body GRPO arm-seed jobs, all nine completed 450/450
steps with return code 0 by 2026-12-30T02:15:10Z, and the validation-only queue started its
first evaluation stage at 02:15:30Z, with no validation result yet (E24/E25/E26/E27). Last
updated: 2026-12-30. Sections 1--7 are the original pre-registration/plan; Section 8 records
the implementation status, evidence-limited conclusions, and revised next experiments, and
E24/E25/E26/E27 record the G4 snapshots.

This plan turns the current code and evidence audit into a pre-registered implementation
sequence for H1--H4. It follows `docs/PAPER/EXECUTION_PLAN.md` and
`docs/PAPER/EVIDENCE_LEDGER.md`. Any number produced later must be added to the evidence
ledger before it appears in the manuscript.

## 0. Freeze rules

- Never write to `/DATA/DATANAS1/wangh` (shared read-only assets and repository).
- Use shared raw data and model weights read-only; write tokenized data, caches, checkpoints,
  and metrics only under `/villa/huangyt24-srt/swirl-with-pam/outputs/paper_pam/`.
- Never use `id_test` or `ood_test` for training or model/hyperparameter selection. Test
  evaluation runs once, after checkpoint and protocol freeze, with explicit `--allow-test`.
- Keep `train`/`val` only in data builders, SFT, GRPO, reward audits, and model selection.
- No `/tmp` or `/` scratch; they are full or nearly full. Use `/dev/shm` or repo-local scratch.
- Do not launch GPU jobs without a measured resource gate (free GPU memory, disk headroom,
  process ownership). Never kill or alter other users' processes.
- Do not silently switch method, tokenizer, decoder offset, metric, truncation policy, seed,
  or dataset scope to make a run fit. A change requires updating this plan and the paper
  protocol before any validation result is inspected.
- No positive PAM/three-body claim, and no physical-state claim, until all applicable gates in
  Section 2.4 pass and `EVIDENCE_LEDGER.md` records the result.

## 1. Readiness findings that drive this plan

### 1.1 Environment and assets

- Base model for policies: shared `models/Liquid_V1_7B` (approximately 17 GB, bf16, 8192
  context). Shared frozen reward candidates: `models/domino_swirl_fdm` and
  `models/swirl_official_idm_iter1` (approximately 18 GB each). All are read-only.
- Local `models/*` directories are skeletons only; current config defaults still point to
  stale `models/Gemma_2B_Liquid*` paths.
- Local `PhysicalAI-datasets/` is a partial mirror. Only 1,322 of 8,779 run VQ directories are
  complete (one more has 4 frames); 7,456 are empty. It cannot support full training.
- Shared raw data are readable at
  `/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes`:
  70,232 transitions, 70,232 actions, 8,779 runs, all four official splits, VQ files, and raw
  RGB frames. Full shared tokenized data are also present but total about 47 GB and should not
  be copied into the 106 GB local volume.
- VQ assets are at shared `vision_tokenizers/chameleon/{vqgan.yaml,vqgan.ckpt}`. `src/image_tokenizer.py`
  imports `chameleon.inference.image_tokenizer.ImageTokenizer`, but the `chameleon` Python
  package is not importable in the active environment checked here. `load_vae()` currently
  cannot run.
- `lpips==0.1.4` and `scikit-image` exist in `/villa/wanghao26/miniforge3/envs/swirl` but the
  active project environment must not depend on another user's mutable env. LPIPS weights
  `alexnet-owt-7be5be79.pth` (SHA256
  `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`) must be provisioned
  locally. `load_local_lpips()` currently returns `None` silently; paper evaluation must fail
  loudly if LPIPS is required and unavailable.

### 1.2 Code gaps and bugs to fix before any scientific run

- `scripts/build_trajectory_data.py` and `scripts/build_sft_data.py` read raw/tokenized data
  and write under the same `--dataset_root`. They need a separate output root so shared raw
  data can be read without copying and local tokenized outputs can be written safely. Samples
  also lack raw-frame indices/paths, which decoded evaluation needs.
- `scripts/audit_data.py` assumes one root for raw and tokenized audits. It needs independent
  raw and tokenized roots and must validate staged frame paths and sample counts.
- `scripts/sft_trajectory.py` defaults to `max_length=4096` and silently truncates longer
  windows (C=3,N=2 FDM prompts are roughly 6.2k tokens). It also does not flush/step a partial
  final gradient-accumulation group at epoch end, so leftover gradients can leak into the next
  epoch. Both are blockers for paper training.
- `scripts/evaluate_trajectory.py` currently exposes only `teacher_forced` and `pam_rollout`,
  uses greedy decoding, and labels greedy generation as teacher forcing. `_add_decoded_metrics`
  passes raw model token IDs to `decoder.decode()` without subtracting the VQ offset
  (`image_start_idx`, 256000); this must be fixed and round-trip tested. It has no plan
  controls, no per-horizon raw-frame motion masking, no LPIPS/motion/background evaluation,
  no fixed multi-seed generation protocol, and no action-format/diversity metrics.
- `src/grpo/three_body_train.py` hard-codes a single `base_model_path` init for all roles and
  fixed FDM→IDM→PAM reward routing. It has no `two_body` or `no_pam_reward` arm switch, no
  per-phase reward weights, no distinct role-initialization check, and retains checkpoints in
  a way that will exhaust disk.
- `src/experiment_pipeline/reward_audit.py` has `perturb_2` identical to `noop` for multi-step
  plans and lacks a length-matched control. Variants must be made distinct and shared with
  H1 evaluation.
- `scripts/aggregate_eval.py` defaults to 1,000 bootstrap resamples and only aggregates single
  inputs; the paper requires 2,000 resamples and paired arm comparisons with gate checks.
- Existing diagnostics from `outputs/domino_action_free_stage1/` provide tested definitions
  for motion masks, source-copy rates, LPIPS regions, and collapse screens. They are a
  reference implementation, not paper results for this protocol.

### 1.3 Resource envelope

- `/villa` had about 106 GB free; `/` was full. One model-only bf16 checkpoint is roughly
  17 GB. A complete 18-run training matrix cannot retain all checkpoints and cannot be
  launched naively.
- Full three-body training may load policy + KL reference + two frozen reward models in bf16
  (roughly 70 GB of weights before activations/offload). Available GPUs were approximately
  47, 45, 2, 13 (99% utilized), and 44 GB free. No full training is authorized until either
  enough free memory appears or a verified offload plan is measured.
- Verified physical alignment and labels are not available. Shared extracted physics/scene
  paths are permission-denied; tarballs are readable but >99% mechanism labels are `unknown`
  and earlier audits found unresolved state/time alignment. H4's physical-state component is
  therefore blocked, not something to fix by choosing an offset post hoc.

## 2. Pre-registered experimental protocol

### 2.1 Data, windows, and splits

- Convention: `T_i = (O_i, A_i, O_{i+1})`; FDM sees `O_s..O_{s+C}` and actions
  `A_s..A_{s+C+N-1}` and predicts `O_{s+C+1}..O_{s+C+N}`; IDM sees all window observations
  and predicts future actions; PAM sees only past actions `A_s..A_{s+C-1}` and predicts future
  actions `A_{s+C}..A_{s+C+N-1}`.
- Primary grid: `(C,N) = (3,2)`, 4 windows per 8-transition run, 35,116 windows total:
  train 25,344 (6,336 runs), val 3,168 (792), id_test 3,168 (792), ood_test 3,436 (859).
- Sensitivity grids built from the same raw data: `(2,2)`, `(1,2)`, and `(3,3)` (expected
  43,895, 52,674, and 26,337 windows respectively if all runs have 8 contiguous transitions;
  exact counts come from the builder and audit). Primary claims use `(3,2)` only.
- Actions are RGB-derived weak motion summaries, not physical mechanism labels. All action
  metrics and PAM/IDM targets are scoped accordingly.
- `id_test` and `ood_test` are evaluated only after the validation gates, seed set, and
  evaluation code are frozen.

### 2.2 Arms, initialization, and budget

All roles start from the same base model, tokenizer, and data order. To avoid initial
self-reward and to keep scorer/reference roles distinct, GRPO arms start from role-specific
SFT checkpoints rather than one shared multi-task model:

| Run | Init | Phases | Reward terms (weights) |
|---|---|---|---|
| `fdm_sft` | base | supervised FDM only | none (SFT) |
| `idm_sft` | base | supervised IDM only | none (SFT) |
| `pam_sft` | base | supervised PAM only | none (SFT) |
| `two_body` | `fdm_sft`, `idm_sft` | 3 iterations × FDM, IDM × 75 steps = 450 | FDM: IDP 1.0; IDM: FDP 1.0; no PAM phase/reward |
| `no_pam_reward` | role SFT checkpoints | 3 iterations × FDM, IDM, PAM × 50 steps = 450 | FDM: IDP 1.0; IDM: FDP 1.0; PAM: FDM-action 1.0 + IDP 0.25 |
| `full` | role SFT checkpoints | 3 iterations × FDM, IDM, PAM × 50 steps = 450 | FDM: IDP 1.0 + PAM 1.0; IDM: FDP 1.0 + PAM 1.0; PAM: FDM-action 1.0 + IDP 0.25 |

- Role SFT checkpoints are distinct directories and must be verified distinct before GRPO.
  `two_body` never loads a PAM model as policy or reward.
- `no_pam_reward` still trains a PAM phase, but removes PAM from the FDM and IDM reward terms.
- `full` uses PAM as a recurrent prior reward in FDM and IDM and as a trained policy in the PAM
  phase.
- Training seeds: 42, 43, 44. For each seed, run the three role SFTs and all three GRPO arms.
  Report every seed, including failures and skipped zero-variance updates. Generation seeds
  (42–45) are separate and are not substitutes for training seeds.
- Budget is matched in optimizer steps per GRPO arm (450 phase steps), not in wall-clock or
  generated tokens; report actual optimizer steps, target tokens, effective batch, skipped
  updates, and GPU-hours. SFT roles use one pass over their task's fixed train windows with
  identical batch size/accumulation/lr; if task sample counts differ, lock the common
  `max_steps = min(task counts) // effective_batch` for all three roles.
- Do not sweep reward weights, iterations, steps, or seeds after inspecting validation. The
  weights above are fixed before the first run.

### 2.3 Generation, controls, and metrics

- Generation protocol for free-running FDM/IDM/PAM: sampling with temperature 0.75, top-p
  0.96, top-k 4096, generation seeds 42, 43, 44, 45, deterministic per transition via the
  fixed `generation_seed(seed, transition_id)` mapping. Greedy output is a separate diagnostic
  and is never used to select a seed or replace the four-seed average.
- Plan controls, shared by reward audit, H1 scoring, and H3:
  - `true`: ground-truth future plan for that window.
  - `copy`/`static`: repeat the last observed action `N` times.
  - `noop`: literal `no change` repeated `N` times (diagnostic; out-of-schema control).
  - `no_plan`: omit the `Future action plan` line from the FDM prompt; not scorable as a
    non-empty plan in H1, report empty rate separately.
  - `shuffled`: future plan from a deterministically selected other window in a fixed plan
    bank, excluding the same run.
  - `length_matched`: other-window plan from the same bank whose tokenized length is closest
    to the true plan; deterministic tie-break by hash.
  - `perturb_1` and `perturb_2`: two distinct single-position perturbations of the true plan
    (not duplicates of `noop`).
  - For validation, the plan bank is the validation split excluding the current run; for
    locked test evaluation, use the frozen validation bank.
- Pixel metrics are computed per generated horizon from `source = last observed RGB frame`,
  `target = future RGB frame h`, `prediction = decoded generated frame h`:
  - Valid region `[0,112,512,400]`; motion mask from `configs/domino_action_free/motion_mask_v1.json`
    applied to source/target RGB pixels; background region is valid-region minus motion mask.
  - Global/motion/background PSNR, SSIM, and LPIPS; valid-image rate; blank/corrupt rate;
    `source_copy_rate` (MAE < 0.01) and `source_copy_similarity`; edge-based collapse-screen
    failure flag (ratio < 0.15, fixed from the existing diagnostic, reported not tuned).
  - Empty motion masks give `None` for motion metrics, never zero; retain the trajectory in
    rates/denominators and report motion-metric coverage separately.
  - Decode failure gives `valid_image_rate=0`, `blank_corrupt_rate=1`, pixel metrics `None`,
    and stays in the trajectory denominator.
  - Save decoded PNGs by default only for the predeclared 100-transition review subset and
    all decoded failures; save tokens, plans, and metrics for every evaluated window. Optional
    `--save-all-images` may be used only with a disk-budget check.
- Action/plan metrics:
  - Teacher-forced per-token NLL and token accuracy; generation action exact match, token
    accuracy, normalized edit distance, per-segment exact match, format/parse validity (exact
    `N` JSON-action objects with the training action schema), empty-plan rate.
  - Diversity: unique-plan rate, token entropy, and mean pairwise normalized token edit
    distance over the four fixed generation seeds per prompt.
- VQ token audits:
  - Agreement with the last observed frame, image-token accuracy/MSE against the target,
    predicted and target horizon-change rates (relative to the last observed frame), and
    change-map agreement. `vq_copy` and raw `source_copy` are mandatory baselines; ground-truth
    VQ reconstruction is a codec-loss control.
- Decoder correctness: subtract the image vocabulary offset before decoding, verify
  encode/decode round-trip against cached VQ tokens, and run the existing spatial-mapping
  audit on the real VQGAN before any paper evaluation.

### 2.4 Hypotheses, endpoints, and gates

The primary statistical unit is one trajectory (`run_id`/window) after averaging horizons and
the four generation seeds within that trajectory. Pair arms on identical windows; require
identical identity sets; exclude missing region metrics pairwise and report the count and
coverage. Use 2,000 run-clustered bootstrap resamples, 95% CIs, seeded 42. Report per-seed
estimates and the three-seed average; apply Holm correction to the H1--H4 primary tests.
H3 uses an intersection-union gate over its two fixed primary contrasts, so both contrasts
must pass without allocating alpha between them.

- **H1 (prior accuracy), validation, C=3,N=2:**
  - Primary: PAM per-token plan NLL contrast `NLL(true) - NLL(length_matched)` (negative favors
    true) on all validation PAM windows, plus ranking accuracy of true over length-matched.
  - Secondary: true vs copy/noop/shuffled; compare `pam_sft`, `no_pam_reward` PAM, and `full`
    PAM, and the untrained/base prior.
  - Gate: primary 95% CI upper bound `< 0`; ranking accuracy `> 0.5` with CI excluding 0.5;
    direction consistent across all three training seeds; no empty-plan or format failure in
    the plan-scoring inputs. Validation only.
- **H2 (variance reduction), validation, C=3,N=2:**
  - Primary: teacher-forced IDM action NLL/accuracy on validation, `full` vs
    `no_pam_reward` (secondary vs `two_body` and `idm_sft`).
  - Guardrails: free-running IDM action metrics/diversity from the four fixed seeds; full must
    retain at least 80% of the control's mean pairwise normalized edit distance (noninferiority
    margin `-0.20` on the ratio) and must not increase invalid/empty-format rate by more than
    0.02. Log within-group reward variance and zero-variance skipped-update fraction; zero
    variance is a failed update, not evidence.
  - Gate: primary improvement 95% CI excludes 0 in favor of `full`; diversity/format
    guardrails pass; direction consistent across seeds.
- **H3 (closed-loop motion), validation, C=3,N=2:**
  - Primary endpoint: motion LPIPS, lower is better. Two fixed primary contrasts:
    1. `full` FDM with `pam` plan vs `full` FDM with `copy` (static) plan (same checkpoint,
       only plan changed).
    2. `full` PAM→FDM vs `no_pam_reward` PAM→FDM.
    Supporting contrast: `full` PAM→FDM vs `two_body` FDM with `copy` plan.
  - Gate for each primary contrast: motion LPIPS difference (full − control) has 95% CI upper
    bound `< 0`; both primary contrasts must pass. Supporting contrast must be in the same
    direction.
  - Noninferiority guardrails (95% CI bounds) for each primary contrast: background LPIPS
    upper bound `<= +0.02`; valid-image rate lower bound `>= -0.01`; blank/corrupt rate upper
    bound `<= +0.01`; source-copy rate upper bound `<= +0.02`; motion-metric coverage lower
    bound `>= -0.02`; collapse-screen failure rate upper bound `<= +0.02`.
  - Report all copy controls (raw copy, VQ copy, ground-truth VQ reconstruction, static, noop,
    no-plan, shuffled, length-matched) and VQ token audits alongside the primary endpoint.
- **H4 (persistence and physical validity):**
  - Persistence: the H3 primary contrast must have the same direction in all three training
    seeds on validation. On the locked test split, evaluate the frozen `full` policy against
    the stronger of the two H3 controls as measured on validation (smaller validation motion
    LPIPS), once, after freeze; its trajectory-level contrast is the fourth primary test under
    Holm. Report every seed and all guardrails; any source-copy collapse, reward-hacking
    signal, or self-reward violation fails H4 regardless of the mean.
  - Physical validity: blocked. No verified physical-state/contact labels exist. Evaluator
    outputs must carry `physical_labels_verified=false` and `physical_state_metrics=null`.
    If independently verified labels become available, add a separate pre-registered physical
    evaluation; do not substitute weak action summaries, fitted offsets, or unverified
    tar-derived labels.

## 3. Implementation work packages

### WP0 — Environment, asset checks, and preflight

Files: `src/image_tokenizer.py` or a new local VQ wrapper, `src/domino/compat.py`,
`src/domino_action_free/evaluate.py`, `src/experiment_pipeline/preflight.py`,
`scripts/run_experiment.py`, configs under `configs/experiments/`.

- Restore/vendor a workspace-owned VQ tokenizer implementation compatible with the shared
  `vqgan.yaml`/`vqgan.ckpt`; do not modify shared files. Verify exact cached-token agreement
  and spatial mapping using the existing `vq_audit` logic on CPU and the evaluation device.
- Provision LPIPS in the chosen project interpreter and checkpoint cache
  (`outputs/paper_pam/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth` or explicit
  `--lpips_checkpoint`), with SHA256 verification. Make `--require-lpips` fail loudly and
  remove silent fallback from paper evaluation paths.
- Extend preflight to check: raw dataset root readable; local tokenized root writable; shared
  model/tokenizer/reward directories complete; VQ files and package import; LPIPS package and
  weights; distinct role/reward/reference paths; free disk headroom; GPU free memory report.
  It must never create files when run without `--preflight-json`.
- Update `configs/experiments/paper_pam.json` defaults to use:
  `raw_dataset_root=${SWIRL_RAW_DATASET_ROOT}`, local
  `dataset_root=${SWIRL_DATASET_ROOT:-outputs/paper_pam/data/c3n2}`, shared model paths via
  environment defaults, and `bootstrap_samples=2000`. Do not hard-code stale
  `models/Gemma_2B_Liquid*` defaults.

### WP1 — Data staging, provenance, and locked configurations

Files: `scripts/build_trajectory_data.py`, `scripts/build_sft_data.py`,
`scripts/audit_data.py`, `src/experiment_pipeline/data_audit.py`,
`src/experiment_pipeline/preflight.py`, `scripts/run_experiment.py`, `configs/experiments/`.

- Add `--output_root` to both builders (default `--dataset_root` for backward compatibility).
  `build_trajectory_data.py` reads raw data from `--dataset_root` and writes tokenized task
  datasets plus `trajectory.done.json` under `--output_root/tokenized`. `build_sft_data.py`
  reads tokenized task data from `--dataset_root` and writes SFT datasets under
  `--output_root/tokenized`. Refuse to write into a read-only root.
- Store in every sample: `past_frame_indices`, `future_frame_indices`,
  `past_frame_paths`, `future_frame_paths` (relative to raw root), `transition_ids` for the
  window, `context_len`, `gen_len`, and source hashes in the done marker. Paths must align
  one-to-one with `frame_image_ids` and future frames.
- Make done markers include builder version, raw transition/action hashes, counts by split
  and task, skip reasons, and maximum token length. Save only after a successful build and
  validate split-pure contiguous windows.
- Add `--raw_dataset_root` and `--tokenized_root` to `audit_data.py` and the audit module.
  In `all` mode audit raw data from the raw root and staged data from the tokenized root;
  report both roots separately. Validate sample fields, frame-path existence, visual tensors
  for a deterministic sample, prompt round-trips, and split isolation. Allow the audit to run
  without requiring local raw VQ files.
- `run_experiment.py` passes raw and output/tokenized roots correctly to `audit_data`,
  `build_trajectory`, `build_sft`, and resolves all default data paths from the staged
  `dataset_root`. Preflight checks both roots.
- Write locked arm/grid configurations (or a deterministic materializer from one checked
  matrix file): role SFTs and three GRPO arms for seeds 42–44 at C=3,N=2, plus sensitivity
  grids and `configs/experiments/paper_pam_test.json`. Stage `three_body` configs name the
  arm, separate role init checkpoints, phase list, per-phase reward weights, and retention
  policy. Set `bootstrap_samples=2000` in paper configs.

### WP2 — Evaluation, controls, metrics, and gate computation

Files: new `src/evaluation/trajectory/plan_controls.py` and `pixel_metrics.py` (or equivalent
reusable wrappers), `src/evaluation/trajectory/vision_metrics.py`,
`scripts/evaluate_trajectory.py`, `src/domino_action_free/{data,evaluate}.py`,
`scripts/evaluate_trajectory.py`, `src/experiment_pipeline/reward_audit.py`,
`scripts/audit_reward.py`, new `scripts/compare_arms.py` (or `evaluate_gates.py`),
`scripts/aggregate_eval.py`.

- Implement the shared plan-variant generator with deterministic selection, no same-run
  bank, length matching, and two distinct perturbations. Use it in both H1 plan scoring and
  reward audit; update `PLAN_VARIANTS` tests and reward-audit monotonicity checks.
- Add evaluator modes to `scripts/evaluate_trajectory.py` (keep old names as aliases):
  - `plan_ranking`: teacher-forced per-token NLL/ranking for PAM (H1), scoring every plan
    variant with the same prompt/tokenizer/EOS; no-plan excluded and reported separately.
  - `action_eval`: IDM/PAM teacher-forced NLL/accuracy plus fixed-seed free-running generation
    with exact match, edit distance, format validity, empty rate, and diversity (H2).
  - `fdm_rollout`: FDM with `--plan_mode {true,pam,copy,noop,no_plan,shuffled,length_matched}`
    and fixed generation seeds, decoding frames and computing pixel + VQ metrics (H3).
  - Keep existing `teacher_forced`/`pam_rollout` as compatibility aliases mapping to explicit
    new modes; update configs to the explicit names.
- Fix decoded metrics: subtract `image_start_idx` before VQ decode; require decoder + LPIPS
  for pixel metrics; compute motion masks from raw source/target frames via the frozen
  `motion_mask_v1.json`; compute per-horizon metrics with the valid region and background
  definition; compute VQ source-copy/target/change audits; import/reuse vetted
  `image_metrics` behavior with equivalence tests. Save `generation_protocol.json` and
  per-record identity fields (`run_id`, `transition_id`, `window_start`, horizon, generation
  seed, arm/checkpoint hash, plan mode) and keep failures as records.
- Add a tracker-independent generation protocol for text plans (temperature/top-p/top-k,
  fixed seed mapping, max completion length) and never select best seeds.
- Implement `scripts/compare_arms.py` to load per-record outputs, average horizons and
  generation seeds within trajectories, verify paired identity, compute 2,000-sample
  run-clustered bootstrap deltas, noninferiority bounds, intersection-union H3 checks, per-seed
  direction, Holm-adjusted H1–H4 results, and missing/coverage reports. It writes a machine-
  readable `gate_report.json` and markdown/CSV tables. It must emit `claim_eligible=false`
  whenever a gate, test lock, or physical-label requirement is unmet.
- Update `aggregate_eval.py`/config to use 2,000 resamples for paper stages; retain old
  defaults only for legacy compatibility, and test that paper configs pass 2,000.

### WP3 — Training orchestration, memory, truncation, and retention

Files: `scripts/sft_trajectory.py`, `src/grpo/three_body_train.py`,
`scripts/run_experiment.py`, `src/experiment_pipeline/preflight.py`.

- `sft_trajectory.py`: default paper `max_length` to 8192 (and assert every batch fits or fail
  loudly; no tail/head truncation for paper runs). Add `--max_steps` support so all three role
  SFTs can use a common step budget if needed. Flush partial gradient-accumulation at epoch
  end with a final optimizer step and zero grads afterward, or choose `drop_last=True` with
  exact step accounting; test both single- and multi-rank paths. Keep final model-only saves;
  clean optimizer/HF checkpoints after successful completion.
- `three_body_train.py`: add `--arm {two_body,no_pam_reward,full}` and per-phase reward lists
  and weights; verify distinct role-init paths and never allow reward == policy by path/weight
  fingerprint (no `allow_self_reward` for paper runs). Implement explicit phase order from the
  arm (`two_body` skips PAM entirely). Record per-phase optimizer steps, tokens, skipped
  zero-variance groups, reward components, plan length/diversity, and checkpoint hashes.
- Checkpoint policy: save model-only latest per role/iteration, keep at most the current
  iteration's role finals plus the next in-progress save, delete trainer `checkpoint-*`
  optimizer states after a successful phase, and run arms sequentially. After an arm's
  evaluation, record hashes/metrics and delete its weights unless disk headroom allows
  retention. Refuse to start a stage whose projected free disk would fall below 20 GB.
- Resource gate: before any GPU job, run a dry-run/preflight that reports free disk, free
  memory, CPU RAM, and estimated checkpoint/data footprint. Run a bounded 2-run SFT smoke and
  a bounded 2-sample evaluator smoke; verify no truncation, correct VQ offset, LPIPS finite,
  and measured peak memory. Full three-body/SFT launch requires either a sufficiently free GPU
  (roughly >=70 GB weights feasibility plus activations) or a tested offload configuration.
  If unavailable, record the blocker; do not silently switch to LoRA or smaller data under
  the paper label.

### WP4 — Freeze, test evaluation, and evidence integration

- After validation gates and any pre-registered validation-only checkpoint selection are
  complete, write a freeze manifest (configs, code hashes, checkpoint hashes, plan bank,
  generation seeds, threshold margins, plan/notes).
- Run `paper_pam_test.json` once with `--allow-test` on `id_test` and `ood_test` for the
  frozen arms. Do not edit hyperparameters, prompts, or metrics afterward.
- Run `compare_arms.py` including the locked-test H4 test and all guardrails. Report negative
  or inconclusive results with CIs; the workshop CFP welcomes focused negative analyses.
- Add only gate-report-backed numbers to `docs/PAPER/EVIDENCE_LEDGER.md`; then update
  `main.tex` tables/figures and workshop copy from generated JSON/figures. Narrow the
  manuscript wording from "all arms share initialization" to the actual role-SFT/common-base
  and matched-budget facts once results exist. Keep H4 physical-validity explicitly blocked
  unless verified labels are obtained.

## 4. Execution sequence and commands

All commands assume `PY=/villa/huangyt24-srt/miniconda3/envs/swirl/bin/python` (or the chosen
project interpreter with the required dependencies), and environment variables set as:

```bash
export SWIRL_PYTHON="$PY"
export SWIRL_RAW_DATASET_ROOT=/DATA/DATANAS1/wangh/datasets/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes
export SWIRL_DATASET_ROOT=outputs/paper_pam/data/c3n2
export SWIRL_MODEL_DIR=/DATA/DATANAS1/wangh/swirl-with-pam/models/Liquid_V1_7B
export SWIRL_IDP_REWARD_MODEL_DIR=/DATA/DATANAS1/wangh/swirl-with-pam/models/swirl_official_idm_iter1
export SWIRL_FDM_REWARD_MODEL_DIR=/DATA/DATANAS1/wangh/swirl-with-pam/models/domino_swirl_fdm
export SWIRL_EXPERIMENT_ROOT=outputs/paper_pam/runs/c3n2
export SWIRL_TRACK_MODE=disabled
export TORCH_HOME=outputs/paper_pam/cache/torch
```

**Gate 0: environment and preflight (after WP0--WP2 implementation).**

```bash
$PY scripts/run_experiment.py --config configs/experiments/paper_pam.json --dry-run
$PY scripts/run_experiment.py --config configs/experiments/paper_pam.json --preflight \
  --preflight-json outputs/paper_pam/preflight.json
```

**Gate 1: build and audit the primary grid (after WP1).**

```bash
$PY scripts/build_trajectory_data.py \
  --dataset_root "$SWIRL_RAW_DATASET_ROOT" --output_root "$SWIRL_DATASET_ROOT" \
  --tokenizer_path "$SWIRL_MODEL_DIR" --context_len 3 --gen_len 2
$PY scripts/build_sft_data.py \
  --dataset_root "$SWIRL_DATASET_ROOT" --tokenizer_path "$SWIRL_MODEL_DIR" \
  --splits train val --tasks fdm idm pam
$PY scripts/audit_data.py --dataset_root "$SWIRL_DATASET_ROOT" \
  --raw_dataset_root "$SWIRL_RAW_DATASET_ROOT" --tokenized_root "$SWIRL_DATASET_ROOT/tokenized" \
  --mode all --tokenizer_path "$SWIRL_MODEL_DIR" --context_len 3 --gen_len 2 \
  --require_splits train val --max_samples_per_dataset 200 \
  --output outputs/paper_pam/audits/data_c3n2.json \
  --csv outputs/paper_pam/audits/data_c3n2.csv --no_track
```

Acceptance: 35,116 aligned windows, split counts above, zero split overlap, every staged frame
path resolves to readable raw RGB, no silent conversion skips, and longest sample fits the
locked max length. Build sensitivity grids only after this passes; keep them under
`outputs/paper_pam/data/{c2n2,c1n2,c3n3}`.

**Gate 2: VQ/LPIPS smoke and frozen-reward audit (after WP0/WP2).**

```bash
# Tiny evaluator smoke on 2 validation windows (writes under outputs only).
$PY scripts/evaluate_trajectory.py --model_path "$SWIRL_MODEL_DIR" \
  --data_path "$SWIRL_DATASET_ROOT/tokenized/trajectory_fdm/val/hf_dataset" \
  --task fdm --mode fdm_rollout --plan_mode copy --max_samples 2 \
  --vq_vae_config_path /DATA/DATANAS1/wangh/swirl-with-pam/vision_tokenizers/chameleon/vqgan.yaml \
  --vq_vae_checkpoint_path /DATA/DATANAS1/wangh/swirl-with-pam/vision_tokenizers/chameleon/vqgan.ckpt \
  --require-lpips --lpips_checkpoint outputs/paper_pam/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth \
  --output outputs/paper_pam/smoke/eval_fdm_c3n2.json

$PY scripts/audit_reward.py \
  --dataset_path "$SWIRL_DATASET_ROOT/tokenized/trajectory_pam/val/hf_dataset" \
  --reward_model_path "$SWIRL_FDM_REWARD_MODEL_DIR" \
  --policy_model_path "$SWIRL_MODEL_DIR" --ref_model_path "$SWIRL_MODEL_DIR" \
  --tokenizer_path "$SWIRL_MODEL_DIR" --output_dir outputs/paper_pam/audits/reward_fdm_c3n2 \
  --max_samples 64 --bootstrap 2000 --device auto --no_track
```

Smoke acceptance: decoded token offsets correct, LPIPS/PSNR/SSIM finite, motion/background
regions correct, failure records preserved. Reward audit acceptance before GRPO: true-plan
score exceeds copy/noop/shuffled/length-matched with paired CIs excluding 0, both distinct
perturbations are ordered as expected, score variance exceeds `1e-8`, and policy/reference/
reward checkpoints are distinct. A reward-audit failure stops GRPO and is recorded as such.

**Gate 3: SFT smoke and multi-seed warm start (after WP3).**

```bash
# First run a bounded 2-run / --debug smoke to measure memory and verify no truncation.
$PY scripts/sft_trajectory.py --model_path "$SWIRL_MODEL_DIR" \
  --data_path "$SWIRL_DATASET_ROOT/tokenized/trajectory_sft" \
  --output_dir outputs/paper_pam/smoke/sft_joint --max_length 8192 --debug \
  --batch_size 1 --gradient_accumulation 8 --seed 42
```

Then train role-specific SFTs for seeds 42, 43, 44 via the per-arm configs. Do not start full
SFT unless preflight reports sufficient free disk/GPU and the smoke peak memory is within
budget. Confirm each role checkpoint is distinct and evaluate `fdm_sft`, `idm_sft`, `pam_sft`
on validation with the new evaluator before any GRPO. Record supervised validation NLL and
copy-baseline diagnostics; do not use test splits.

**Gate 4: GRPO arms and validation hypotheses (after role SFTs + reward audit).**

Run `two_body`, `no_pam_reward`, and `full` for each seed with separate experiment roots and
sequential cleanup. Log every phase/reward-component/variance/step-audit metric. After each
arm, evaluate validation with all required plan modes and four generation seeds using the
pinned configs. Run `compare_arms.py` to produce per-seed and pooled H1/H2/H3 gate reports.
Stop on any gate failure; do not tune on validation results or launch test.

**Gate 5: freeze and locked test (only if validation protocol is frozen).**

Create the freeze manifest, run `paper_pam_test.json` once with `--allow-test`, compare the
pre-specified stronger-control contrast, and write `gate_report.json`. Update the evidence
ledger and paper only from that report. Keep H4 physical validity marked blocked unless
verified labels exist.

## 5. Tests and acceptance criteria

Run after each work package; the plan-drafting baseline was `207 passed`, and the current
suite after the new merge-shard tests reports `232 passed, 3 warnings` on 2026-12-26 (E18):

- Builder/audit tests: separate raw/output roots, read-only-source protection, split isolation,
  contiguous frames, frame paths/indices align with token frames, done-marker counts, audit
  works with staged tokenized data and shared raw data.
- Decoder/metric tests: offset subtraction correct; cached-token round-trip; missing/failed
  decode retained; empty-mask motion metrics `None`; background region excludes motion/valid;
  LPIPS noninferiority sign; deterministic seeds; no `/tmp` writes.
- Plan/evaluator tests: all plan modes deterministic, no same-run bank, length matching,
  distinct perturbations, no-plan prompt omits plan line, H1 NLL excludes no-plan, action
  format parser, diversity math, horizon/seed averaging, paired identity checks, cluster
  bootstrap 2,000.
- Gate tests: H3 intersection-union, noninferiority directions, Holm adjustment, per-seed
  consistency, physical-blocked flag, `claim_eligible=false` on missing gates, test-split
  guard without `--allow-test`.
- Training tests: arm phase/reward/weight mapping, distinct role-init enforcement, two-body
  never loads PAM, no silent SFT truncation, partial-accumulation flush/zeroing, checkpoint
  cleanup/dry-run, preflight resource checks.
- Commands: `python -m py_compile` on modified files; `pytest -q`; `bash -n` on any changed
  shell script. Do not treat the old 207-pass suite as covering new code until these targeted
  tests pass.

## 6. Resource blockers and decisions (plan-drafting snapshot; current status in §8)

The resource constraints below reflect the 2026-12-22 snapshot and were later superseded by
the 8x80 GiB GPU / large repo-local storage environment. The active blocker is scientific:
Gate G2 was failed through v1/v2 but passes under the frozen v3 protocol (E23); the separately
pre-registered frozen G4 rev2 protocol has since launched nine three-body GRPO arm-seed jobs
(E24), none completed or evaluated at the dated snapshot.

- **Disk:** full core matrix (3 seeds × [3 role SFTs + 3 GRPO arms]) cannot keep every 17 GB
  checkpoint on 106 GB. The plan assumes sequential evaluation/cleanup and checks headroom
  before every stage; even then, retaining initial role SFTs while training an arm peaks near
  100 GB before data/logs/in-progress saves. A writable scratch volume or quota increase is
  required for the full matrix. Until provided, only resource-safe subsets/smokes may run, and
  they cannot satisfy H4 multi-seed claims.
- **GPU:** current 44–47 GB free GPUs do not cover roughly 70 GB of bf16 role weights without
  a measured offload strategy. Reward audits and small evaluator smokes may fit; full
  SFT/GRPO is blocked until free memory or tested offload exists.
- **Dependencies:** the chameleon/VQ import and local LPIPS weights must be fixed in WP0; no
  paper evaluation is valid without them.
- **Physical validity:** H4's state/contact component stays blocked until independently
  verified physical labels are available. No fallback offset fitting or weak mechanism labels
  may be presented as ground truth.
- **Open decision for the user before full runs:** provide external writable scratch (or free
  at least roughly 300 GB for the full matrix), or explicitly narrow the run matrix (for
  example one seed, with no H4 claim). Switching to LoRA/adapters or reducing data would be a
  protocol change and is not part of this plan.

## 7. Deliverables

1. Updated environment/preflight and asset hash evidence.
2. Local staged C=3,N=2 tokenized data with audit JSON/CSV and provenance hashes; sensitivity
   grids only after the primary audit passes.
3. Tested plan-control, decoder/pixel-metric, action-evaluation, comparison/gate, and
   training-arm code with new tests passing.
4. Locked per-arm/grid configs and the locked test config; frozen smoke diagnostics.
5. Reward-audit report, SFT validation diagnostics, and (when resources allow) three-seed
   validation gate report for H1–H3; locked test gate report for H4 persistence.
6. Evidence-ledger entries and paper/figures updated only from generated `gate_report.json`,
   with every unrun or blocked item explicitly marked.

## 8. Current execution status and revised plan (2026-12-26)

### 8.1 Implemented and verified

- Engineering framework, locked configs, canonical tokenized data for primary `c3n2`, and
  sensitivity data grids `c1n2`, `c2n2`, `c3n3` all exist and pass audits (E12, E16). Test
  suite: `232 passed, 3 warnings` (E18). No test split was used for selection.
- Nine role-SFTs completed for FDM/IDM/PAM x seeds 42--44 with separate checkpoints and
  three cross-role frozen reward audits (E13/E14). Validation CE (seed order 42/43/44):
  FDM `0.612326/0.611391/0.611534`; IDM `0.100092/0.100446/0.100012`; PAM
  `0.067081/0.066451/0.066571`.
- Gate G2 failed for base and all three supervised FDM checkpoints (E11/E14): all return
  `passed=false`; true-minus-copy deltas are `+0.000244/-0.000015/+0.000168` (tiny), and
  controls/perturbation monotonicity fail the pre-registered checks. No GRPO step is allowed.
- PAM role-ranking evaluation is complete for seeds 42--44 (E15; 3,168 official-val records
  each): true-plan NLL is lower than copy, shuffled, length-matched, and perturbed controls
  with paired cluster-bootstrap 95% CIs excluding zero; ranking accuracy is `0.9438--0.9459`
  and true-is-best `0.789--0.797`. This is supervised trajectory-ranking diagnostic evidence
  only, not closed-loop/PAM GRPO/three-body positive evidence.
- IDM seed-42 role evaluation is available (E17): 12,672 records (3,168 x 4 seeds), teacher
  NLL `0.100091`, format validity `1.0`, but the free-run evaluator used `--max_new_tokens
  128` while target length averages `227.68`; generated exact match/edit distance are
  truncation-confounded and must not be interpreted as unconstrained plan recovery. IDM seeds
  43/44 were still running at the 03:40 UTC snapshot; FDM seeds 42--44 were queued.
- No closed-loop PAM-to-FDM, GRPO, locked-test, or verified physical-label evaluation exists.

### 8.2 What is not implemented / still missing

1. Complete 3-seed IDM and FDM role evaluation reports and CIs (current queue).
2. Corrected IDM action-generation cap (>=256 tokens) to remove the 128-token truncation;
   FDM frame rollout is configured separately and must be confirmed not to inherit that cap.
3. A Gate G2 recovery experiment with a **new** pre-registered validation audit protocol
   (disjoint from the already inspected subset; no test usage) and at most a small declared
   intervention. Current results require keeping G2 failed until such a protocol passes.
4. Executed GRPO arms (`two_body`, `no_pam_reward`, `full`) and matched ablations; blocked by
   G2, not by missing code/config. Sensitivity-grid training is also unrun.
5. Closed-loop PAM->FDM evaluation (H3): a validation-only diagnostic with frozen SFT roles
   is possible after the queue, but no positive H3/test claim is possible yet.
6. H4 physical-validity evaluation: blocked by missing verified contact/state labels and
   unverified RGB/physics timing.
7. Final paper figures/tables/compute disclosure and workshop 4-page revision; no positive
   three-body claim can be added.

### 8.3 Revised experiment sequence (replaces naive "run GRPO after SFT")

- **Step 1:** let the existing supervisor finish IDM 43/44 and FDM 42--44, verifying merged
  record counts/identity and logging summaries; label IDM free-run outputs as truncated.
- **Step 2:** run a corrected IDM free-run protocol with `max_new_tokens >= 256` (separate
  artifact), keeping the old capped artifact for audit provenance.
- **Step 3:** execute the frozen G2 diagnostic/re-audit above. Stop if it fails; do not use
  validation repeatedly to tune the reward. If it passes, only then authorize fixed-budget
  GRPO/three-body arms and `compare_arms.py` H1--H4 reports.
- **Step 4:** after any passed reward gate and primary validation, freeze the protocol and
  run the locked test once (`--allow-test`). Keep H4 marked blocked without verified labels.
- **Step 5:** regardless of G2 outcome, update the manuscript and workshop copy to report the
  completed role-SFT/PAM ranking and negative reward-audit findings, the revised gate status,
  and exactly which experiments remain; do not convert pending cells into results.

### 8.4 Impact on conclusions and claim boundaries

- Supported now: the mathematical prior formulation; reproducible data/interface controls;
  role-SFT checkpoints can achieve low teacher-forced loss and valid formats; supervised PAM
  ranks true plans above matched controls on validation; supervised FDM reward still fails
  action-conditioning criteria; physical labels remain inadequate.
- Not supported: PAM GRPO reward validity, three-body improvement, PAM-to-FDM closed-loop
  motion gain, H2--H4 empirical claims, C/N robustness, or physical-state accuracy.
- Paper positioning: method + diagnostics/negative gate result, with a concrete, falsifiable
  next experiment; positive three-body claims are explicitly deferred until all gates pass.

### 8.5 Execution update (2026-12-27): cancelled queue and frozen G2 recovery

- The old role-eval queue (stopped after IDM 43/44 merged) and the queued corrected-IDM-256
  and closed-loop diagnostics were intentionally cancelled to free the 8 GPUs. IDM 43/44
  merged files have `12,672` records each and SwanLab runs `5guftagt`/`kzpkm4gw`; all IDM
  free-run values remain cap-128 truncated diagnostics. No FDM role eval, corrected IDM-256,
  or closed-loop result exists.
- G2 recovery protocol was frozen before any new scoring/training in
  `docs/PAPER/G2_RECOVERY_PROTOCOL.{json,md}`: 128 transitions / 120 runs disjoint from old
  E11/E14 audits, nested perturbation definitions, fixed 792-step action-contrastive
  intervention from `sft_fdm_s{42,43,44}/final`, and all three seeds must independently pass.
- Full train-only paired dataset built: `50,688` rows / `25,344` pairs, max length `6,786`,
  zero bad pairs. Fixed contiguous pair sharding and DeepSpeed boundary-before-step; 8-GPU
  2-step smoke passed. Full sequential seed-42--44 training launched 2026-12-27 04:24:49 UTC
  and completed; see 8.6 for the frozen audit outcome (G2 remains failed; GRPO blocked).

### 8.6 G2 recovery outcome (2026-12-27 06:33 UTC; E21)

- All three contrastive recovery seeds completed the fixed 792-step budget. Primary nested
  audit on the frozen 128-transition/120-run subset (E20 manifest): seed 42 **PASS**, seed
  43 **PASS**, seed 44 **FAIL** only on `monotonic_perturb_1_gt_perturb_2`.
- Seed 44 nested perturbation means: `perturb_1=-0.765091`, `perturb_2=-0.764870` (difference
  `-0.000221`); all other seed-44 checks pass. All three seeds pass all control CI checks
  (`true-copy` +0.0059 to +0.0126; `true-noop` +0.093 to +0.104), role separation, finite
  scores, and nonzero variance.
- Because the frozen rule requires all three seeds to pass independently, **Gate G2 remains
  FAILED**; no threshold/definition/seed/subset change is allowed on this confirmation
  subset. Legacy secondary reporting also fails seed 44 and does not override primary.
- Local suite after all code changes: `234 passed, 3 warnings in 15.33s`. Local audit
  mirrors are in `docs/PAPER/g2_recovery_audit/`.
- Action: stop GRPO/three-body expansion and finalize the method/diagnostic paper with the
  two-pass/one-near-tie outcome and strict gate failure. Do not report the passing seeds as
  an overall G2 pass.


### 8.7 G2 v3 update (2026-12-28; E23)

- After v2 failed nested ordering in 2/3 seeds, development diagnosis built schema-valid
  nested triplets (`true`, `perturb_1`, `perturb_2`) and tested ordinal hinge training.
  An unanchored triplet variant collapsed on validation static-JSON prompts (static-plan CE
  >1000; clamped reward -10), so positive CE anchors (`0.5` on perturb_1, `0.25` on
  perturb_2) were added to bound perturbed-row CE.
- Frozen fresh v3 protocol (`docs/PAPER/G2_RECOVERY_V3_PROTOCOL.json`, raw sha256
  `3f24c4e4a688d251918cb15f6fd065cd8d31ceaccbb25922b966e2c8232f2372`, frozen
  `2026-12-28T06:21:56Z`) excluded all old audits and v1/v2, selected 256 new one-per-run
  validation transitions / 256 runs from 1,356 eligible transitions / 342 runs, and audited
  the three anchored checkpoints.
- All three seeds pass every common and nested check with 256/256 nested-order wins:
  seed 42/43/44 mean `perturb_1 - perturb_2` = `+0.032001/+0.031479/+0.032604`; true-copy
  deltas `+0.001534/+0.000919/+0.001225` with 95% CI lower bounds > 0. Gate summary
  `docs/PAPER/g2_recovery_v3_audit/gate_summary.json`: `passed=true`, 3/3 seeds.
- **Gate G2 passes under v3**. v1 and v2 remain failed and preserved. Frozen G4 rev2 then
  launched nine three-body GRPO arm-seed jobs; all nine are training-complete with return
  code 0 (4,050/4,050 total, no reported error/OOM) as of 2026-12-30T02:15:10Z (E27). A
  validation-only queue for 39 stages and 21 gate-required artifacts verified the final
  checkpoints and started at 02:15:30Z; no validation stage had completed at the 02:15:43Z
  snapshot, and no validation result, closed-loop, or locked-test evaluation exists. Local
  full suite: `241 passed`.
