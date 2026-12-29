# Gate G2 recovery protocol (frozen 2026-12-27 04:16:20 UTC)

Canonical JSON: `docs/PAPER/G2_RECOVERY_PROTOCOL.json` (local mirror of
`/data/swirl-with-pam/repo/outputs/paper_pam/recovery_g2/protocol/g2_recovery_protocol.json`).
Local JSON sha256: `ba8a0d3c29875a172efaa7cf6139e720827c6fddbdec3d58bb2accf0beaa3a41`.

This protocol and the intervention budget below were frozen **before any recovery model
scores were computed or any recovery training was started**. They must not be changed after
observing confirmation-subset results, and the subset must not be used for tuning.

## Audit subset

- Source: official validation `trajectory_pam/val/hf_dataset` using only rows with `split=val`.
- Excluded all 64 transition IDs / 64 run IDs appearing in the old E11/E14 audit summaries
  (`reward_fdm_c3n2`, `reward_fdm_sft_s{42,43,44}_c3n2`), leaving 2,912 eligible transitions.
- Seed `20261227`; sort eligible IDs by `sha256('20261227:<transition_id>')`; take first 128.
- Selected subset: 128 transitions, 120 unique runs. Selected-ID list sha256:
  `50d3c3a35817ecef8b5d6a91d79878463442d31b1c3d31a72d00659db9c642a6`.
- Audit uses `num_samples=128`, `bootstrap=2000`, `batch_size=1`, `noop_text='no change'`,
  variance epsilon `1e-8`, paired scores on the same transitions.

## Perturbation correction

- Legacy bug (E14): old `perturb_1` corrupted only the final future action and old
  `perturb_2` corrupted only the first future action; both corrupted one of two actions, so
  the old `perturb_1 > perturb_2` ordering was not a severity ordering. Legacy mode remains
  available for explicit, separately-labelled re-reporting and is not used to tune.
- Primary recovery gate uses **nested** perturbations: `perturb_1` replaces the final future
  action with `no change`; `perturb_2` replaces the final two future actions with `no change`
  (for N=2 this is the all-no-op content).

## Frozen intervention

- Initialize separately from existing supervised checkpoints
  `roles/c3n2/sft_fdm_s{42,43,44}/final`.
- Train on `trajectory_fdm` train split only; adjacent positive/corrupted pair rows built by
  `scripts/build_fdm_contrastive_pairs.py` with seed `20261227` and training-split-only data.
- Controls are balanced across copy, no-op, shuffled (2 slots), length-matched (2 slots),
  perturb-last and perturb-first, with deterministic fallback if a sampled control equals the
  true plan.
- Objective per pair: `CE_true + weight * ReLU(margin - (CE_corrupted - stopgrad(CE_true)))`,
  where `CE` is mean-token causal LM loss and `stopgrad` applies to the positive CE inside the
  hinge. Positive and corrupted rows are adjacent gradient-accumulation micro-batches.
- Hyperparameters: `contrastive_weight=1.0`, `margin=0.03`, `optimizer_steps=792`,
  per-rank micro-batch `1`, gradient accumulation `2`, world size `8`, `lr=2e-5`,
  `weight_decay=0.01`, warmup ratio `0.03`, `max_grad_norm=1.0`, `max_length=8192`,
  seeds `42,43,44`, fixed budget with **no early stopping or validation selection**.

## Gate criteria

All original G2 criteria apply on the frozen subset: finite scores; true mean greater than
copy, no-op, shuffled and length-matched means; paired cluster-bootstrap 95% CI lower bounds
above zero for true minus each control; true score std above `1e-8`; nested perturbations
available, distinct and `true > perturb_1 > perturb_2` means; reward checkpoint distinct from
policy and reference checkpoints. **All three recovered seeds must pass independently.**

Legacy perturbations may be reported separately on the same subset as a descriptive
secondary summary only after the primary nested audit; they cannot be used to tune or to
override the primary gate.

## Status

- Rebuilt full train-only contrastive dataset: 50,688 rows (25,344 pairs), max length 6,786;
  direct pair/order inspection found 0 bad pairs.
- Smoke test fixed two engineering bugs before full training: (1) contiguous shard alignment
  for flattened pairs (`Dataset.shard(..., contiguous=True)` in contrastive mode), and
  (2) reading DeepSpeed's gradient-accumulation boundary before `step()`; 8-rank 2-step smoke
  exited 0 and produced a saved checkpoint.
- All three seeds completed the fixed 792-step budget and were audited on the frozen
  128-transition subset. Seed 42 and seed 43 passed all primary checks; seed 44 passed every
  check except strict nested ordering (`perturb_1` mean `-0.765091` vs `perturb_2` mean
  `-0.764870`; difference `-0.000221`). Because the frozen gate requires all three seeds to
  pass independently, **Gate G2 remains FAILED**. No retuning, additional intervention, or
  gate-threshold change is permitted on this confirmation subset. Legacy perturbation
  summaries were also failing for seed 44 and are secondary only. Full numbers are in
  `EVIDENCE_LEDGER.md` E21 and `docs/PAPER/g2_recovery_audit/`.
