# Shared-repository import and evidence handoff (2026-12-20)

## Scope and access policy

- Source: `/DATA/DATANAS1/wangh/swirl-with-pam`.
- Destination and future working repository: `/villa/huangyt24-srt/swirl-with-pam`.
- Source access was read-only. No file, directory, permission, or Git state in the source
  repository was created, edited, deleted, or reset. Source paths that denied access were not
  used as evidence and were not modified.
- Import method: `rsync --ignore-existing` for existing trees, followed by explicit filtered
  copies of small evidence and metadata files. Local files that already existed (and were
  sometimes newer) were retained rather than overwritten by older shared copies.
- All source artifacts needed for this handoff are now local. The source repository should not
  be treated as a dependency after this date.
- Content-addressed inventory: `docs/shared_snapshot_20261220/IMPORT_MANIFEST.json`
  (98 imported repository files, plus per-tree file counts, byte sizes, and tree SHA-256 for
  the local snapshot and copied artifact mirrors).

## Imported local code and configuration

New source packages imported to `src/`:

- `domino/`: DOMINO data/codec/contract helpers and physics schema pipeline (`physics_*.py`).
- `domino_action_free/`: action-free paired-loss data, diagnostics, evaluation, and collection.
- `domino_pilot/`: Domino temporal/attribution/gated pilot and SWIRL-PAM pilot utilities.
- `future_frame/`: MOVi-A future-frame implementation and generation review.
- `natural_language_idm/`: natural-language IDM prompt/interface/probe utilities (only readable
  modules; denied modules remain absent).
- `transition_idm/`: weak-reference transition IDM extraction, contracts, training, evaluation.

New scripts imported to `scripts/`: DOMINO physics build/evaluate/review/verify, DOMINO
SFT preparation/launch/summarization, DOMINO FDM/IDM eval and launch wrappers, resource and
adapter helpers, and data-download resume tests.

New configs imported to `configs/`: `domino_action_free/`, `domino_physics/`,
`domino_sft/`, and `future_frame/`.

New tests imported to `tests/`: `test_domino_action_free*.py`, `test_domino_diagnose.py`,
`test_domino_final_collection.py`, `test_domino_physics.py`, `test_domino_pilot.py`,
`test_domino_rebuild.py`, `test_domino_sft.py`, `test_domino_temporal.py`,
`test_download_resume.py`, `test_future_frame.py`, `test_natural_idm_probe.py`,
`test_natural_language_idm.py`, `test_swirl_pam.py`, and `test_transition_idm.py`.

Local-only compatibility additions:

- `src/ssim_compat.py` provides a NumPy SSIM fallback because `scikit-image` is not installed
  in the swirl environment. `domino_action_free/evaluate.py` and `future_frame/review.py` try
  `skimage` first and fall back to this implementation.
- `pytest.ini` sets `testpaths = tests` and `pythonpath = src`, preventing pytest from
  collecting unrelated `src/evaluation/gedit/test_gedit_score.py` and making merged tests
  importable without shell-specific `PYTHONPATH` setup.
- `.gitignore` now excludes local artifact mirrors `data/`, `eval/`, and
  `PhysicalAI-datasets/` in addition to existing ignored `models/`, `checkpoints/`,
  `outputs/`, `datasets/`, and binary/test/cache files.

Preserved local versions (not overwritten by older shared versions) include:
`src/utils.py`, `src/data/*` trajectory contract files, `src/grpo/*`, `src/grpo_idp/*`,
`src/train/sft.py`, `scripts/build_sft_data.py`, `scripts/build_trajectory_data.py`,
`scripts/sft_trajectory.py`, `scripts/run_domino_*` local wrappers as applicable, and the
existing local 17 test modules. Their behavior is covered by the passing local test suite.

## Imported snapshot and evidence mirrors

`docs/shared_snapshot_20261220/` is a self-contained snapshot of readable documentation:

- `root_reports/`: root reports including `Action_free_physical_world_model.md`,
  `DOMINO_PHYSICS_SCHEMA_V1_REPORT.md`, `DOMINO_PHYSICS_SCHEMA_V1_RUNBOOK.md`,
  `DOMINO_SFT_REPORT.md`, `DOMINO_SFT_RUNBOOK.md`, `STAGE1_EXPERIMENT_REPORT.md`,
  `STAGE1_REPRODUCE.md`, `SEQ_INPUT_{DESIGN,PLAN,SUMMARY}.md`, `SESSION_HANDOFF.md`,
  `README.md`, and `ChatGPT - 物理规律.pdf`.
- `docs/`: readable 2026-09/10 reports including `DOMINO_PROGRESS_SUMMARY_20260922.md`,
  `DOMINO_SWIRL_PAM_{PILOT,V2}.md`, `DOMINO_ATTRIBUTION_DIAGNOSTICS.md`,
  `FUTURE_FRAME_IMPLEMENTATION.md`, `FUTURE_FRAME_PAIRED_PILOT.md`,
  `TRANSFERABLE_TRANSITION_IDM.md`, `NATURAL_LANGUAGE_TRANSITION_IDM.md`,
  `WORLDBENCH_DOMINOES_ANALYSIS.md`, plus readable assets/images.

Filtered local mirrors (metadata/small artifacts only; not complete training datasets or weights):

| Tree | Files | Bytes in manifest | Scope |
|---|---:|---:|---|
| `models/` | 61 | 88,392,359 | configs, tokenizer JSONs, loaders, provenance metadata; no model weights |
| `checkpoints/` | 308 | 2,114,142 | JSON/small metadata only |
| `eval/` | 4,497 | 684,379,672 | files up to 5 MB from readable eval runs |
| `data/` | 1,031 | 114,924,769 | files up to 20 MB |
| `outputs/` | 5,308 | 652,254,889 | files up to 20 MB from readable output directories |
| `PhysicalAI-datasets/` | 13,280 | 401,525,827 | metadata, splits, indices, small token samples; no full raw archive |

Large raw weights (domino_swirl_fdm ~18 GB, swirl_official_idm_iter1 ~18 GB,
Liquid_V1_7B ~16 GB, FLUX.2-klein-base-4B ~15 GB) and raw datasets were intentionally not
copied. A prior partial weight copy was stopped and removed. Metadata copies may therefore be
partial if their source copy was interrupted; the manifest records the actual local bytes and
tree hash, not an assumption of completeness.

## Inaccessible or unmerged shared content

The following were not readable/merged and are not evidence:

- Shared unreadable source: `src/clevrer/`, `src/dynamic_latent*/`, `src/model_screening/`,
  and unreadable modules under `src/natural_language_idm/` (including `joint_interface.py`,
  `latent_compare.py`, `pam_rank_audit.py`, `protocol_audit.py`, `reward_audit.py`) and
  `src/domino_pilot/swirl_baseline.py`.
- Shared scripts/tests observed as unreadable/dry-run-only: dynamic-latent launch scripts
  (`run_dynamic_latent_v1*`, `run_dynamic_latent_v2*`), `fetch_aurora_diagnostic.py`,
  `fetch_flux_klein_pilot.py`, `launch_clevrer_pilot.py`, `launch_latent_comparison.py`,
  `resume_natural_idm_local.py`, and tests including `test_domino_swirl_baseline.py`,
  `test_dynamic_latent_v2_1.py`, `test_joint_interface.py`, `test_latent_compare.py`,
  `test_natural_reward_audit.py`, `test_pam_rank_audit.py`.
- Shared October/November result directories and reports that denied access (for example
  `dynamic_latent_v2_*`, `final_summary_20261103_zh`, `domino_motion_showcase_20261103` and
  portions of `outputs/`/`docs/`) were excluded. Their claims are not used in the paper or
  experiment conclusions.
- A readable `.env.domino.local` was inspected only to understand local executable/data/model
  path conventions; it was not copied and no secret values are reproduced here. Its recorded
  `WANDB_MODE=disabled` does not replace SwanLab logging requirements for new experiments.

## Key usable evidence retained

1. **Dominoes SFT/data audit (readable):** official split counts are 6,336 train
   trajectories / 50,688 pairs, 792 validation / 6,336 pairs, 1,651 test / 13,208 pairs.
   More than 99.15% of train mechanism labels are `unknown`; legacy data could leak
   split/identity and future actions. These limitations prohibit mechanism-accuracy claims.
2. **Attribution/pilot results (readable):** teacher-forced loss can collapse while generated
   rollouts remain near source copy; sparse/dense history and gated latent dynamics show no
   clear motion gain over paired baselines/source-copy. These remain diagnostic negative
   evidence, not positive method claims.
3. **Stage-1 action-free pilot (readable):** M1 motion LPIPS was worse than B1
   (`+0.04965`, 95% CI `[+0.03722, +0.06390]`); statistical/content gate was not passed and
   none of the pilot results authorize a positive physical-learning claim.
4. **Physics-factorized IDM schema v1.2 (readable):** preserved 8,779 runs / 70,232
   transitions; 287,341 directly color-linked dynamic objects, 6,801 inferred ground objects,
   1,978 unverified objects; high-confidence physical candidates 51,431 (36,188 train,
   4,652 val), 0 samples releasable to SFT. Critical blocker: raw physics/COM timestamp is not
   aligned to RGB (run 0: 0.0586176 m initial position discrepancy) and camera intrinsics have
   fy inconsistency; contact/action/external-force labels are missing or unknown. This blocks
   physical mechanism supervision.
5. **IDM/PAM and future-frame diagnostics (readable):** transition IDM format fit and
   ranking improve on weak references but independent physics verification remains
   `false`/`grpo_allowed: false`; PAM rank fit 118/118 versus holdout 14/28, val 17/30,
   dev 7/11; MOVi-A future-frame smoke has a prefix-conditioning/object-loss failure. No
   trained PAM or three-body checkpoint exists in readable models/checkpoints.
6. **Current usable foundation:** canonical trajectory windows, split guard, prompt/label
   contracts, reward/reference separation, standalone train/eval interfaces, and 181 local
   tests now pass. This supports engineering reuse for staged experiments, not a claim of
   trained PAM/GRPO gains.

## Verification

- `TMPDIR=/dev/shm/tmp /villa/huangyt24-srt/miniconda3/envs/swirl/bin/python -m pytest -q`
  → **181 passed, 3 warnings in 10.98s** (includes all 54 prior tests and 127 imported tests;
  `pytest.ini` handles source paths).
- `pytest --collect-only` → 181 tests collected, no collection errors.
- `py_compile` on imported source/scripts previously passed; compatibility patches should be
  recompiled in the final verification step.
- Cover note: n/a (not an article).
