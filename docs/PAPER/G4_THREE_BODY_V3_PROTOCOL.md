# G4 Three-Body GRPO Protocol (v3)

Frozen: `2026-12-28T08:22:11Z` (revision 2)  
Protocol ID: `g4_three_body_v3`  
Machine-readable spec: `docs/PAPER/G4_THREE_BODY_V3_PROTOCOL.json`

Revision note: revision 2 changes only `dataloader_num_workers` from 1 to 0 after a premature full launch reached ~1.98 TB host RAM due to forked worker duplication of optimizer memory; that attempt was stopped after one optimizer step and its partial outputs are discarded/archived. No validation or paper evidence was produced.

## Precondition
- Gate G2 passed under frozen v3 recovery protocol (`docs/PAPER/G2_RECOVERY_V3_PROTOCOL.json`, raw sha256 `3f24c4e4a688d251918cb15f6fd065cd8d31ceaccbb25922b966e2c8232f2372`); v1/v2 remain failed and unchanged.
- No GRPO or three-body run existed before this protocol freeze.

## Arms and budgets
- Seeds: `42, 43, 44`.
- `two_body`: 3 iterations × (FDM 75 + IDM 75) = 450 optimizer steps.
  - Rewards: FDM `idp=1.0`; IDM `fdp=1.0`.
- `no_pam_reward`: 3 iterations × (FDM 50 + IDM 50 + PAM 50) = 450 optimizer steps.
  - Rewards: FDM `idp=1.0`; IDM `fdp=1.0`; PAM `fdm_action=1.0 + idp=0.25`.
- `full`: 3 iterations × (FDM 50 + IDM 50 + PAM 50) = 450 optimizer steps.
  - Rewards: FDM `idp=1.0 + pam=1.0`; IDM `fdp=1.0 + pam=1.0`; PAM `fdm_action=1.0 + idp=0.25`.
- Shared GRPO settings: `per_device_batch_size=1`, `num_generations=4`, `chunk_size=1`, `learning_rate=1e-6`, `beta=0.04`, `gen_len=2`, `max_completion_length=128`, gradient checkpointing, `dataloader_num_workers=0`, temperature `0.75`, top-p `0.96`, top-k `4096`.

## Initialization
- FDM: G2-v3 anchored FDM checkpoints per seed (`outputs/paper_pam/recovery_g2_v3/ordinal_anchored_roles/sft_fdm_s{seed}/final`).
- IDM/PAM: original C=3,N=2 role-SFT checkpoints (`outputs/paper_pam/roles/c3n2/sft_{idm,pam}_s{seed}/final`).
- Distinct role checkpoint fingerprints are checked in every phase; exact fingerprints are in the JSON protocol.

## Training implementation
- Single-GPU-per-job DeepSpeed ZeRO-2 with CPU optimizer offload (`src/grpo/ds_config_zero2_cpu_offload.json`), bf16 parameters, AdamW semantics via DeepSpeedCPUAdam, `cpuadam_cores_perc=0.125`, `pin_memory=false`.
- TRL 0.25.1 compatibility: custom `_prepare_inputs` bypasses TRL generation buffering; TRL's duplicate reference model is suppressed because KL is computed by the explicit CPU-offloaded `RefModelProvider`; single-process generation uses `synced_gpus` only when torch.distributed is initialized.
- Each phase saves a final model-only checkpoint; trainer optimizer checkpoints are removed; previous same-role iteration checkpoints are deleted after a newer final is saved. Resume is disabled; `save_strategy=no` avoids optimizer-state checkpoint writes.
- `DeepSpeedEngine.destroy()` and reference clearing run between phases to release GPU/CPU memory.
- Full runs use `SWIRL_TRACK_MODE=online`; smoke used `SWIRL_TRACK_MODE=disabled`.
- Launching 9 arm-seed training jobs across 8 GPUs (8 concurrent, 9th queued), each with unique `MASTER_PORT`, assigned `CUDA_VISIBLE_DEVICES`, `RANK=0 LOCAL_RANK=0 WORLD_SIZE=1`, `TORCH_EXTENSIONS_DIR=/data/swirl-with-pam/tmp/torch_extensions`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Smoke evidence (engineering only)
- Full-arm seed 42, 1 step per phase, passed FDM→IDM→PAM:
  - FDM: 5m06s, peak GPU 58.27 GiB, 8200 generated tokens.
  - IDM: 3m13s, peak GPU 55.97 GiB, 512 generated tokens.
  - PAM: 2m44s, peak GPU 56.09 GiB, 512 generated tokens.
- Local mirrors of phase audits and log: `docs/PAPER/g4_v3_smoke/`.
- Local full test suite after revision-1 code edits: `241 passed, 3 warnings`; targeted tests after revision-2 `dataloader_num_workers=0` change: `25 passed, 3 warnings`.

## Evaluation and freeze
- Validation only; generation seeds `42,43,44,45`; `max_new_tokens=256` on all evaluation stages; paired gate report in `outputs/paper_pam/g4_v3/gates/validation`; 2,000 bootstrap samples; alpha 0.05; bootstrap seed 42.
- Per-seed evaluation stages: `two_body` 1, `no_pam_reward` 2, `full` 10 (copy, PAM, no-op, no-plan, shuffled, length-matched, perturb_1, perturb_2 plus IDM/PAM-family evaluations as materialized).
- Final checkpoints are the last iteration role checkpoints; no validation-based selection or early stopping.
- `id_test` and `ood_test` remain locked until all validation runs are complete and a final freeze manifest is written; then evaluate once with `--allow-test`.
- H4 physical-state/contact claims remain blocked pending verified physical labels; `claim_eligible=false` until all gates and locks are satisfied.
