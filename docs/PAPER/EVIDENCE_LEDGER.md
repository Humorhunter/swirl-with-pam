# Evidence ledger

Canonical list of results that may be cited in the paper. Each row names the readable source
artifact. If a result is not here, it must not appear in the manuscript. `PENDING` marks
experiments that have not been run.

Access note (2026-12-19): readable shared reports cover 2026-07-24 through 2026-09-28 and
readable outputs through 2026-09-26. Several October/November shared directories
(`dynamic_latent_v2_*`, `final_summary_20261103_zh`, `domino_motion_showcase_20261103`) and
some reports are not readable by this account; their claims are intentionally excluded.

## E1. Dominoes sparse vs. dense history (paired dev)

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/outputs/domino_temporal_v3/20260920T145152Z/RESULTS.json`
and `REPORT.md`; summary in `docs/DOMINO_PROGRESS_SUMMARY_20260922.md`.

Protocol: 256 train / 32 val / 16 dev trajectories, 2,048 training windows, LoRA r16/alpha32,
1,024 optimizer steps, seed 42, single training seed, 3 historical frames -> 2 future frames.
The dev split was reused during method development. Final ID/OOD test untouched. SPARSE:
t-30, t-15, t; DENSE: t-10, t-5, t; targets t+15, t+30.

| Method | Global PSNR | Global SSIM | Global LPIPS | Motion PSNR | Motion SSIM | Motion LPIPS | Background LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPARSE | 22.7215 | 0.5537 | 0.1631 | 10.9961 | 0.1872 | 0.3033 | 0.1603 |
| DENSE | 22.7254 | 0.5535 | 0.1627 | 11.0054 | 0.1852 | 0.3024 | 0.1600 |
| RAW_COPY | 34.4926 | 0.9788 | 0.0197 | 11.1295 | 0.2242 | 0.2390 | 0.0160 |
| VQ_COPY | 22.7156 | 0.5532 | 0.1630 | 11.0117 | 0.1871 | 0.3046 | 0.1602 |
| GT_VQ_RECONSTRUCTION | 23.7878 | 0.5634 | 0.1514 | 18.9564 | 0.6117 | 0.1308 | 0.1516 |

Paired bootstrap (2,000 resamples, scene-level, horizons averaged; ID/OOD stratified):
- DENSE - SPARSE motion LPIPS: -0.000986, 95% CI [-0.002610, +0.000537] (n=12).
- DENSE - SPARSE motion SSIM: -0.002010, 95% CI [-0.004025, -0.000445] (n=12).
- DENSE - SPARSE global LPIPS: -0.000343, 95% CI [-0.000975, +0.000336] (n=16).
- DENSE - VQ_COPY motion LPIPS: -0.002194, 95% CI [-0.004957, +0.000016].
- Decision string in artifact: `NO_CLEAR_MOTION_GAIN`.

Token audit:
- SPARSE: source agreement 0.989685, target agreement 0.827148, predicted horizon change
  0.125 tokens, ground-truth horizon change 137.5625 tokens.
- DENSE: source agreement 0.982269, target agreement 0.827667, predicted horizon change
  0.4375 tokens, ground-truth horizon change 137.5625 tokens.
- Valid image rate 1.0, blank/corrupt rate 0.0 for both; not evidence of physical correctness.

Interventions (2 validation trajectories only; diagnostic, not dev performance):
- SPARSE swap_older changes 82 / 4096 tokens; repeat_last changes 42 / 4096.
- DENSE swap_older changes 67 / 4096; repeat_last changes 103 / 4096.

## E2. Gated latent dynamics paired pilot

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/outputs/domino_gated_pilot/20260920T024717Z/REPORT.md`;
protocol in `docs/DOMINO_GATED_PILOT.md`.

Protocol: 32 train trajectories / 160 windows, 128 optimizer steps, seed 42, 16 dev trajectories.
Status: `NOT_YET_IMPROVED`.

| Group | Global LPIPS | Motion LPIPS | Motion SSIM | Background LPIPS |
|---|---:|---:|---:|---:|
| B-SEQ | 0.1913 | 0.4168 | 0.1359 | 0.1757 |
| G-BASE | 0.1912 | 0.4168 | 0.1359 | 0.1757 |
| G-DYN | 0.1912 | 0.4168 | 0.1359 | 0.1757 |
| SOURCE-COPY | 0.0738 | 0.3716 | 0.1863 | 0.0535 |

Paired differences:
- G-DYN - B-SEQ motion LPIPS: -2.762e-5, 95% CI [-1.572e-4, +1.036e-4].
- G-DYN - G-BASE motion LPIPS: +3.166e-5, 95% CI [-6.669e-5, +1.401e-4].
- G-DYN - SOURCE-COPY motion LPIPS: +0.045159, 95% CI [+0.032013, +0.058351].
- Collapse-screen failure rate 0 for all learned groups.

## E3. Copy-collapse attribution and small-sample overfit

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/outputs/domino_attribution/20260920T063326Z/RESULTS.json`
and `REPORT.md`; protocol in `docs/DOMINO_ATTRIBUTION_DIAGNOSTICS.md`.

Codec controls (Global LPIPS / Motion LPIPS):
- train: raw_copy 0.05161 / 0.33850; vq_copy 0.18357 / 0.38780; gt_reconstruction 0.14923 /
  0.14136.
- val: raw_copy 0.06759 / 0.38178; vq_copy 0.18125 / 0.41537; gt_reconstruction 0.13729 /
  0.14674.

Eight-trajectory overfit diagnosis:
- train TF global CE 0.83111 -> 0.00686; train TF motion CE 3.76637 -> 0.02577.
- train generated motion LPIPS 0.38863 -> 0.14135; token agreement with input 98.862% -> 76.714%.
- val TF global CE 1.15315 -> 1.92908; val TF motion CE 4.49580 -> 6.92440.
- val generated motion LPIPS 0.51694 -> 0.51611; val token agreement 94.946%.

Condition interventions (2 trajectories; changed tokens / 4096):
- repeat_last 49; reverse 1528; gate_off 2.
- These show sensitivity to some conditions, not correct use of them.

## E4. FDM and IDM overfit / leakage audit on Dominoes

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/DOMINO_SFT_REPORT.md`;
`/DATA/DATANAS1/wangh/swirl-with-pam/outputs/domino_sft/`.

Data audit:
- 6,336 train trajectories / 50,688 F1 frame pairs; val 792 / 6,336; test 1,651 / 13,208.
- Train mechanism label `unknown`: 50,261 / 50,688 = 99.1576%. Reliability of mechanism,
  intervention, direction, and target supervision is absent.
- The original build merged splits and used future action ids as completion; legacy pipeline
  could leak split/trajectory identity and future state.

FDM 32-sample diagnostic (token loss on fixed samples):
- Base zero-shot: train 1.2550757844; sampled fixed-test 1.2265244126.
- +200 steps (lr 1e-5): train 0.9390363880; fixed test 0.9705629647.
- +300 steps (lr 3e-5, overfit diagnostic): train 0.0552437262; validation 32-sample
  1.8554205894; fixed 4-trajectory test 1.6868198812.
- Qualitative failure at 32-step/overfit: object position/identity errors remain; small-sample
  memorization does not imply physical state generalization.

IDM 32-sample diagnostic:
- From base overfit 100 steps: JSON exact match 28.125%, invalid 71.875%.
- Resume +100 steps: exact match 84.375%, invalid 15.625%.
- Refine +200 steps at lr 3e-5: exact match 100%, invalid 0%; train token loss
  0.000015535.
- All 32 labels are `unknown`; mechanism accuracy / intervention F1 / direction / target
  accuracy are `null` (zero known-label support). Format overfit passes; physical capability
  does not.

## E5. Stage-1 paired action-free pilot

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/STAGE1_EXPERIMENT_REPORT.md`.

Protocol: 64-run overfit, 128 optimizer steps, paired B1/M1, 128 fixed dev trajectories
(ID/OOD 64 each), 640 generations per method, 4 fixed generation seeds (not training seeds).

Key results:
- B1 vs M1 vs source-copy: global LPIPS 0.18172 / 0.23137 / 0.04540;
  motion LPIPS 0.33866 / 0.37455 / 0.27920.
- M1 - B1 motion LPIPS +0.04965, 95% CI [+0.03722, +0.06390] (M1 worse).
- Gate: statistical gate not passed, `NOT_PASSED`, pilot not authorized.

## E6. Weakly supervised transition IDM and PAM ranking

Sources:
- `/DATA/DATANAS1/wangh/swirl-with-pam/docs/TRANSFERABLE_TRANSITION_IDM.md`
- `/DATA/DATANAS1/wangh/swirl-with-pam/outputs/transition_idm_v1/20260922_first/idm_sft/REPORT.md`
- `/DATA/DATANAS1/wangh/swirl-with-pam/docs/FUTURE_FRAME_IMPLEMENTATION.md` (summary of
  2026-09-26 PAM rank repair).

Transition IDM v1:
- 32 train / 8 val scenes, 160 visual-point tracks, 320 point-time entries, 272 supported,
  48 unknown; 23/32 train and 5/8 val scenes yield contrastive descriptions.
- IDM SFT 128 updates: posterior CE 2.1589 -> 0.3017; causal CE 2.0117 -> 0.2822.
- Weak-reference ranking accuracy posterior 0.35 -> 0.55; causal 0.45 -> 0.55.
- Generated format rate 1.0; independent physical accuracy `null`; `physics_verified: false`,
  `grpo_allowed: false`.
- Caveat: visual points are not semantic objects or physical state; reference is automatic.

PAM rank repair (per accessible progress note):
- True-motion over copy ranking: fit 118/118, train holdout 14/28, val 17/30, dev 7/11.
- Large fit-to-holdout gap; not sufficient for physical reward; no GRPO run.

## E7. Future-frame interface smoke (MOVi-A)

Source: `/DATA/DATANAS1/wangh/swirl-with-pam/docs/FUTURE_FRAME_IMPLEMENTATION.md`.

- 8 optimizer steps per group (B-SEQ, P-BASE, P-PHYS), 8 train / 2 val scenes, single window.
- Engineering run completed; content/learning gate failed.
- Prefix intervention on scene 3017: P-BASE/P-PHYS lose objects; removing P-BASE prefix restores
  objects; adding prefix to B-SEQ makes objects disappear. Shared-state prefix was a direct
  fault point on that sample.
- B-SEQ retains objects but does not beat source-copy; no claim of learned correct motion.
- P-FULL state-image consistency not implemented; physical loss applied to latent state only.

## E8. Physics-factorized IDM schema v1.2 audit (blocked before SFT)

Source: local snapshot `docs/shared_snapshot_20261220/root_reports/DOMINO_PHYSICS_SCHEMA_V1_REPORT.md`
(imported 2026-12-20; see `docs/SHARED_IMPORT_20261220.md`).

- Preserved 8,779 runs / 70,232 transitions across train/val/id_test/ood_test.
- Object identity: 287,341 dynamic objects linked by color table, 6,801 inferred grounds,
  1,978 objects with incomplete state verification; 51,431 high-confidence physical candidates
  (36,188 train, 4,652 val); **0 samples released for SFT**.
- 31 tests passed; 120 sampled runs re-extracted with matching source-member hashes and
  120/120 deterministic serialization matches.
- Blocker: raw physics/COM frame time is not verified against RGB (run 0 ball USD initial
  position differs by 0.0586176 m from COM frame 0; camera fy inconsistency); contact,
  action, and external-force labels also remain missing/unknown. Do not treat candidate
  indices as verified image supervision or mechanism accuracy evidence.
- Gate: not passed; no IDM continued-SFT launched.

## E9. Imported shared evidence status and local reproducibility

Sources: `docs/SHARED_IMPORT_20261220.md`,
`docs/shared_snapshot_20261220/IMPORT_MANIFEST.json`, and readable reports under
`docs/shared_snapshot_20261220/`.

- Local import completed for readable new code/configs/tests/docs and filtered metadata;
  unreadable 10–11 month reports remain excluded. No trained PAM/three-body checkpoint exists
  in readable models/checkpoints.
- Local test suite after import: **181 passed, 3 warnings in 10.98s** under the swirl
  environment; `pytest.ini` adds `src` to path and restricts collection to `tests/`.
  After the decoupled experiment-pipeline and preflight additions the suite is **207 passed,
  3 warnings** (unit/contract tests only; no trained-model result).
- Local compatibility additions: pure-NumPy SSIM fallback when `scikit-image` is absent; no
  change to shared source. This supports future experiments but is not a scientific result.

## E10. Reproducibility framework and smoke tests (this repository)

Sources: `docs/LONG_HORIZON_PLAN.md` (2026-12-14 to 2026-12-18 entries), tests under `tests/`.

- Unified window convention `T_i=(O_i,A_i,O_{i+1})`, C past transitions, N future transitions.
- FDM prompts include past observations/actions and future action plan; IDM prompts all
  observations; PAM prompts action history. FDM SFT labels are future VQ tokens with one
  `<eoi>` per frame; IDM/PAM labels are action text plus EOS.
- Split guard rejects `id_test`/`ood_test` for training; SFT reads official train/val only.
- `ensure_token_embeddings` only grows embeddings: model vocab 264192, tokenizer length 256000;
  shrinking previously dropped image-token rows and caused CUDA index failure.
- Unit tests: 207 passed (`pytest -q` as of 2026-12-21; includes E9's 181 plus 26
  experiment-pipeline/tracking/statistics/preflight tests).
- Decoupled pipeline components: raw/tokenized data audits, frozen-reward audits for
  true/copy/no-op/shuffled/perturbed plans, standalone PAM GRPO with role gates,
  trajectory/SwanLab tracking with local fallback, evaluation copy baselines, cluster
  bootstrap aggregation, and dry-run/resumable orchestrator. These are engineering checks;
  no reward-audit outcome or trained-PAM/three-body metric has been produced here.
- Real smoke: 2 runs -> 8 windows; `future_image_ids` length 2050 = 2 * 1025; FDM
  teacher-forced generation produced 2048 image tokens; token accuracy 0.03857421875;
  image-token MSE 10103732.721191406.
- Untrained PAM rollout emitted an empty plan, so action metrics were 0; this is model
  behavior, not a script exception.
- No trained PAM or three-body checkpoint exists in `/DATA/DATANAS1/wangh/swirl-with-pam/models`.

## PENDING experiments (must not be reported as results)

- P1. Trained three-body cycle (FDM -> IDM -> PAM) on train; evaluate official val and held-out
  id/ood test.
- P2. Ablations: FDM only, IDM only, two-body FDM+IDM, three-body without PAM, full three-body,
  different C/N windows.
- P3. Multi-seed runs (>=3) with mean and trajectory-level confidence intervals.
- P4. Reward/KL audit: reward variance, effective optimizer steps, KL/reference separation,
  no self-reward leakage.
- P5. Closed-loop PAM -> FDM rollout metrics: action exact match, action token accuracy,
  image token accuracy/MSE, optional VQ-decoded PSNR/SSIM, and physical-state analog if
  available.
- P6. PAM action-conditioned FDM reward monotonicity on held-out transitions and a comparison
  against the static-copy prior.
- P7. Non-leaking action supervision or explicit oracle-action diagnostic. All current Dominoes
  mechanism labels are >99% unknown; no physical-mechanism accuracy can be claimed.
