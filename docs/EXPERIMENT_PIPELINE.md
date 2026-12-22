# Trajectory Experiment Pipeline

This pipeline runs the SWIRL trajectory FDM/IDM/PAM experiments as reproducible,
resumable stages. It is intentionally split into small CLIs that can be run
standalone or orchestrated from one JSON configuration.

## Components

| Layer | File | Purpose |
|---|---|---|
| Common utilities | `src/experiment_pipeline/common.py` | Environment expansion, atomic JSON/JSONL writes, file locks, command logs, metric sanitization |
| Statistics | `src/experiment_pipeline/metrics.py` | Cluster bootstrap confidence intervals and paired deltas |
| Tracking | `src/experiment_pipeline/tracking.py` | Local JSONL/meta tracking plus SwanLab mirror with graceful fallback |
| Stage runner | `src/experiment_pipeline/stage.py` | Fingerprinted stage directories, status/summary/plan files, locks, skip/resume/force |
| Data audit | `scripts/audit_data.py` | Read-only raw/tokenized dataset checks, split overlap, alignment, SFT checks |
| Reward audit | `scripts/audit_reward.py` | Frozen FDM reward ranking checks across true/copy/no-op/shuffled/perturbed plans |
| Training | `src/grpo/train_grpo.py`, `src/grpo_idp/train_grpo.py`, `src/grpo_pam/train_grpo.py`, `scripts/sft_trajectory.py`, `src/grpo/three_body_train.py` | Task training with local/SwanLab tracking and reward component metrics |
| Evaluation | `scripts/evaluate_trajectory.py` | Token/image metrics, copy baselines, optional PAM rollout, optional decoded metrics |
| Aggregation | `scripts/aggregate_eval.py` | CSV/JSON summaries with trajectory/run-clustered bootstrap CIs |
| Preflight | `src/experiment_pipeline/preflight.py` | Non-mutating dependency, test-split, code-path, and external-resource readiness report |
| Orchestrator | `scripts/run_experiment.py` | Config-driven multi-round pipeline, checkpoint resolution, safety checks, preflight CLI |
| Template | `configs/experiments/paper_pam.json` | Example paper-PAM/three-body experiment graph |

## Environment

```bash
export SWIRL_PYTHON=/path/to/env/bin/python
export SWIRL_DATASET_ROOT=/path/to/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes
export SWIRL_MODEL_DIR=/path/to/Gemma_2B_Liquid
export SWIRL_IDP_REWARD_MODEL_DIR=/path/to/frozen-idp-reward
export SWIRL_FDM_REWARD_MODEL_DIR=/path/to/frozen-fdm-reward
export SWIRL_EXPERIMENT_ROOT=/path/to/experiment-output
```

The template checks that reward and policy/reference checkpoints are distinct;
provide real, separate frozen checkpoint directories when running for real.
For local tracking tests use `SWIRL_TRACK_MODE=disabled` or `local`; `auto`
uses SwanLab online when credentials are present and otherwise local/offline.

## Quick Start

```bash
# Validate the whole graph without executing commands or creating files
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json --dry-run

# Validate dependencies and external paths without running stages.
# Exit code 0 = ready, 2 = missing resources or invalid graph.
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json --preflight \
  --preflight-json outputs/preflight.json

# Dependency/config-only validation (skip filesystem path checks)
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json --preflight --skip-path-checks

# Run/resume from where the last successful stages stopped
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json

# Re-run one or more named stages (dependencies are not auto-run)
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json --only eval_pam aggregate_eval --force

# Explicitly unlock held-out test evaluation (blocked by default)
$SWIRL_PYTHON scripts/run_experiment.py \
  --config configs/experiments/paper_pam.json --allow-test
```

Dedicated audit CLIs can also be run directly:

```bash
$SWIRL_PYTHON scripts/audit_data.py --dataset_root "$SWIRL_DATASET_ROOT" \
  --mode all --tokenizer_path "$SWIRL_MODEL_DIR" --output audit.json --csv audit.csv

$SWIRL_PYTHON scripts/audit_reward.py \
  --dataset_path "$SWIRL_DATASET_ROOT/tokenized/trajectory_pam/val/hf_dataset" \
  --reward_model_path "$SWIRL_FDM_REWARD_MODEL_DIR" \
  --policy_model_path "$SWIRL_MODEL_DIR" \
  --ref_model_path "$SWIRL_MODEL_DIR" \
  --output_dir outputs/reward_audit --no_track
```

## Configuration

`configs/experiments/paper_pam.json` uses:

- `defaults`: environment-expanded paths and shared parameters.
- `${lower_case_name}` placeholders: substituted from `defaults` (for example
  `${dataset_root}/tokenized/trajectory_pam/val/hf_dataset`).
- `${ENV_VAR}` or `${ENV_VAR:-fallback}`: environment expansion.
- `rounds`: a list of rounds, each a list of stages. `pipeline` is accepted as a
  single-round shorthand. Stage directories are prefixed `r<round>_<name>`.

Supported stage types:

- `audit_data`, `build_trajectory`, `build_sft`
- `sft`
- `audit_reward`
- `train_fdm`, `train_idm`, `train_pam`
- `train_three_body`
- `eval`
- `aggregate`

### Checkpoint References

`model_path`, `reward_model_path`, `ref_model_path`, `pam_model_path`, and
`fdm_checkpoint`/`idm_checkpoint`/`pam_checkpoint` accept:

- `"initial"` or a path: resolve to `defaults.model_path` or that path.
- `{"source": "stage", "name": "sft"}`: resolve to that stage's checkpoint
  (`.../final` for SFT, output directory for standalone GRPO).
- `{"source": "three_body", "name": "train_three_body", "phase": "pam"}`
  optionally with `"iteration"`/`"round"`: resolve to
  `<output>/checkpoints/<stage>/<phase>_iter<last>/final`.
- Optional `"round"` on any reference to target a specific round.

For standalone `train_pam`, a reward equal to policy is rejected, and reward
equal to KL reference is rejected. Use `allow_self_reward=True` only for legacy
diagnostics.

## Stage Semantics

Each stage is identified by a fingerprint of its config and relevant source
files. Files are written under:

```text
<output_root>/
  stages/<rN_stage>/<fingerprint>/
    plan.json
    status.json
    summary.json
    metrics.json
    run.log
    tracking/
      metrics.jsonl
      run_meta.json
  checkpoints/<rN_stage>/
  evaluations/rN_eval_*/rN_eval_*.json
```

- Successful stages are skipped when re-run with the same fingerprint.
- `--force` re-executes them even if successful.
- Failed stages record status and traceback and raise.
- A per-stage `fcntl` lock prevents concurrent runs of the same stage.
- `--dry-run` prints the exact commands and creates nothing.
- `--preflight` prints a JSON readiness report (and optionally writes it with
  `--preflight-json`) without creating stage directories. It checks stage types,
  duplicate names, forward/unknown checkpoint references, aggregate inputs,
  held-out test-split blocking, stage code paths, the Python executable, output
  parent writability, and referenced data/checkpoint paths. `--skip-path-checks`
  validates only configuration dependencies. Exit code 0 means ready; 2 means
  at least one error is reported.

## Tracking

`ExperimentTracker` always writes local `metrics.jsonl` and `run_meta.json` and
mirrors scalars to SwanLab when enabled. Modes:

- `disabled`: local files only, no SwanLab call.
- `local` / `offline`: SwanLab local/offline logging.
- `online`: SwanLab cloud logging.
- `auto`: `online` when API credentials are detectable, otherwise `local`.

Set via `SWIRL_TRACK_MODE`, `swirl.mode`/`defaults.tracking.mode`, or
`--tracking-mode`. Stage commands receive consistent `SWIRL_TRACK_*` variables.
Only global rank 0 creates tracking artifacts; other distributed ranks receive
a no-op tracker so local JSONL/meta files are never raced. `run_meta.json`
stores the resolved tracking metadata and sanitized run config. Training
callbacks forward trainer logs and final runtime/global step; failures are
recorded in `run_meta.json`.

## Metrics and Evaluation

Training logs include reward mean/std/min/max, per-reward-component means,
within-group reward variance, advantage magnitude/std, zero-std group fraction,
completion length, and runtime. PAM training additionally validates checkpoint
role separation and maps `future_action_ids` to the IDP reward API.

`evaluate_trajectory.py` records per-sample `transition_id`, `run_id`, `split`,
and elapsed seconds, plus:

- VQ-copy baseline: repeat the last observed frame `gen_len` times.
- Action-copy baseline: repeat the last past action `gen_len` times.
- Deltas of candidate metrics against copy baselines.
- PAM rollout empty-plan indicator and generated action-plan records.
- Optional decoded pixel metrics for candidate and VQ-copy frames.

`aggregate_eval.py` groups records by task/mode/data path and reports cluster
bootstrap CIs (`ci_low`, `ci_high`) clustered by `transition_id` (falling back
to `run_id`), while preserving the original one-row-per-input CSV behavior.
A JSON aggregate file is written alongside the CSV.

## Safety and Evidence

- `id_test` and `ood_test` paths are rejected by default throughout the
  orchestrator, as well as by training/data builders. `--allow-test` is an
  explicit final-evaluation opt-in.
- Audits are read-only with respect to datasets; they never write under the
  dataset root.
- This pipeline does not fabricate metrics or claims. Paper claims remain
  pending until real checkpoints/data are supplied and GPU runs are completed.

## Tests

```bash
TMPDIR=/dev/shm/tmp $SWIRL_PYTHON -m pytest -q
```

New tests cover tracking, locks/skip/force/failure, preflight readiness and
failure modes, raw/tokenized audits, reward-audit gates, PAM collation/role
validation, copy baselines, clustered aggregation, test-split blocking,
checkpoint resolution, and template dry-runs.
