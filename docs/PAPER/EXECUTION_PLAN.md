# Execution plan and evidence gates

This plan separates what can be written now from what requires new experiments. The method-and-protocol paper can be completed from existing artifacts and code-level
verification. Any positive-method claim requires the pending gates below.

## 0. Freeze rules

- Every numeric claim must trace to `docs/PAPER/EVIDENCE_LEDGER.md`.
- Do not touch `id_test`/`ood_test` for model selection.
- Do not run unbounded GPU jobs. Prefer small, time-boxed diagnostics on available GPUs; if
  memory/load is unsuitable, record the blocker and continue paper work.
- Do not modify the shared repository `/DATA/DATANAS1/wangh/swirl-with-pam`.
- Use `/dev/shm` or repository-local temporary directories; `/tmp` and `/` may be full.
- Do not read unreadable October/November directories or infer their results.
- No trained-PAM or three-body-gain wording until gates pass.

## 1. Claim-to-evidence gates

### G0. Reproducibility integrity (must pass before submission)

- `pytest tests/ -q` passes (currently 207 passed; see E9/E10 in `EVIDENCE_LEDGER.md`).
- `python -m py_compile` on modified source/scripts passes.
- `bash -n scripts/train_trajectory.sh` and CLI `--help` checks pass.
- Data builder rejects non-contiguous windows and split conflicts; train/val/test isolation tests
  pass.
- Real-data smoke remains reproducible with `build_trajectory_data.py --limit 2` and
  `evaluate_trajectory.py --task fdm --mode teacher_forced`.

### G1. Loss-vs-rollout dissociation (already evidenced; keep as diagnostic claim)

- Report teacher-forced CE and free-running motion metrics side by side.
- Include RAW_COPY and VQ_COPY baselines.
- Report trajectory-level paired bootstrap and single-seed status.
- Gate for positive wording: free-running motion metric must beat VQ_COPY with CI excluding 0.
  Current evidence fails this gate (`NO_CLEAR_MOTION_GAIN`).

### G2. PAM reward validity (not yet run)

- On held-out transitions, action-conditioned FDM reward assigns higher score to true action
  plan than to copy/no-op and shuffled plans.
- Reward monotonicity holds for at least 2 action perturbations; score variance is nonzero.
- Reward is computed by a frozen checkpoint distinct from the policy; KL reference is separate
  from reward model (`allow_self_reward` must remain explicit).
- Gate: pass on a pre-registered train/val subset before any PAM GRPO step is interpreted.

### G3. Closed-loop PAM -> FDM (not yet run)

- Evaluate on fixed official val and held-out final test with PAM plan -> FDM frames.
- Report action exact match/accuracy, image token accuracy/MSE, optional VQ-decoded PSNR/SSIM,
  and copy-baseline deltas.
- Gate: improvement over FDM-with-true-plan / static-plan baselines with trajectory-level CI.
  A format-only or empty-plan result does not pass.

### G4. Three-body vs ablations (not yet run; main-track method requirement)

- Ablations: FDM only, IDM only, two-body FDM+IDM, three-body without PAM reward, full
  three-body, different C/N.
- At least 3 training seeds; report mean and trajectory-level 95% CI.
- Freeze hyperparameters before test; report compute per run.
- Gate: full three-body improves primary free-running metric over strongest paired ablation on
  held-out test with CI excluding 0. Otherwise the paper remains a method/protocol manuscript with explicitly pending empirical claims.

## 2. Hourly-wake plan (7 wakes total)

| Wake | Main outcome | Deliverables | Stop condition |
|---|---|---|---|
| 1 | Inventory, evidence ledger, related work, paper thesis | `RESEARCH_NOTES.md`, `EVIDENCE_LEDGER.md`, `PAPER_OUTLINE.md`, `EXECUTION_PLAN.md` | Done when claims map to readable artifacts and no fabricated numbers |
| 2 | Complete manuscript skeleton | `main.tex` with all sections/tables/placeholders; `refs.bib` verified metadata | Every table row resolves to ledger; pending marked visually |
| 3 | Code/framework audit | Section 6 accuracy; test/smoke log summary; known limitations list | No untested component described as validated |
| 4 | Bounded GPU diagnostics (if resource permits) | Time-boxed reward/PAM/rollout audit or recorded blocker | Do not start full training unless G2 passes and a clear budget exists |
| 5 | Integrate results and figures | Regenerate figures from JSON; update tables/CIs/limitations | All figures script-derived; no hand-entered numbers |
| 6 | Independent review pass | Internal reviewer checklist, fixed claims, tightened abstract/intro, compile check | Remove overclaims; fix reproducibility gaps |
| 7 | Final report/package | PDF/LaTeX package checklist, final status report | State completed contributions, blockers, and exact next experiments |

## 3. Paper package layout

```
docs/PAPER/
  RESEARCH_NOTES.md      related work, venue strategy, auto-research notes
  EVIDENCE_LEDGER.md     canonical numbers and source paths
  PAPER_OUTLINE.md       claim-to-evidence outline and section plan
  EXECUTION_PLAN.md      gates and wake schedule
  PAPER_DRAFT.md         readable prose draft
  main.tex               arXiv/NeurIPS-style LaTeX draft
  refs.bib               verified bibliography entries
```

## 4. Resource policy

- No experiment runs in this wake unless there is clear free GPU headroom and the run is
  time-boxed to <= 30 minutes.
- Check `nvidia-smi` read-only before any GPU job; do not kill or pause other users' processes.
- One process per eligible GPU at a time; limit allocator memory; log to repository-local or
  `/dev/shm` paths.
- If resources are insufficient, write the exact blocker and continue manuscript/audit work.
