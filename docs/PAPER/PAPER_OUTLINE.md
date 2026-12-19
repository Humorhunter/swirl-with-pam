# Paper outline: diagnostic/framework paper

## Working title

**Beyond Falling Loss: Diagnosing Copy Collapse and Interface Failures in Latent-Action
Visual World Models**

Alternative titles:
- *Why Latent-Action World Models Do Not Move: A Diagnostic Study of Multi-Step Physical
  Prediction*
- *From Token Fit to Physical Failure: Auditing Latent-Action World Models on Dominoes*

## One-sentence thesis

On multi-step synthetic physical scenes, latent-action visual world models can achieve large
teacher-forced CE reductions while free-running generation remains near static copy; we
identify the measurable failure modes, separate them with controlled diagnostics, and specify
the data/objective/evaluation conditions required before claiming a physical world model.

## Contribution claims (claim-to-evidence ladder)

| Claim | Evidence | Strength / wording |
|---|---|---|
| C1. Teacher-forced loss does not imply free-running future dynamics. | E3 overfit: train CE 0.831->0.007, val CE 1.153->1.929; E4 FDM overfit train loss 0.055 vs val 1.855/test 1.687; E1 token agreement 98-99% and horizon change 0.125-0.438 vs GT 137.56. | Strong within tested Dominoes subset; phrase as diagnostic, not universal impossibility. |
| C2. More history and a gated latent-dynamics module do not by themselves fix static copying. | E1 DENSE-SPARSE motion LPIPS -0.00099 CI crosses 0; E2 G-DYN-B-SEQ -2.76e-5 CI crosses 0; both models remain worse than source-copy on motion LPIPS. | Strong paired null on reused dev with one seed; state single-seed limitation. |
| C3. High-capacity small-sample fit can hide physical supervision failure. | E4 FDM/IDM 32-sample overfit: token CE/format near zero, validation/test worse, all 32 IDM labels unknown; E5 M1 worse than B1. | Strong for those diagnostics; do not generalize to all training budgets. |
| C4. Split, label, prompt, and token-accounting errors can create false apparent progress. | E4 legacy split merge/future-action labels; E7 prefix failure; E8 vocabulary truncation and `<eoi>` accounting; E6 weak IDM reference gap. | Engineering audit evidence; phrase as concrete pitfalls documented in this stack. |
| C5. A reproducible three-body schema plus explicit reward/reference separation is necessary but not sufficient. | E8 canonical windows/prompts, frozen reward vs KL ref, split guard, rollout/eval, 54 tests and real smoke; PENDING P1-P7. | Framework contribution; no trained PAM/three-body gains claimed. |

## Section plan (NeurIPS-style, target 9-page main text)

### 1. Introduction
- Motivation: world models need transition prediction, but action-labeled trajectories are costly.
- SWIRL-style latent-action learning and why multi-step physical video is harder: continuous
  high-dimensional observations, latent motion confounders, and free-running exposure bias.
- Gap: prior positive results emphasize single-step or language-conditioned tasks; physical
  multi-step state-only learning lacks an honest diagnostic protocol.
- Contributions: (i) controlled diagnostic taxonomy/protocol, (ii) empirical dissociation
  between CE and free-running motion with copy baselines and paired CIs, (iii) reproducible
  three-body trajectory specification and audit checklist.
- Explicit scope statement: this version is a diagnostic/framework paper; no positive
  three-body result is claimed.

### 2. Related work
- SWIRL (Qiu et al., 2026) and reciprocal FDM/IDM training.
- Identifiability of latent actions/controlled world models (Lachapelle 2025; Zhang 2026).
- Latent-action world models in the wild (Garrido et al., 2026), ATM failure analysis
  (Chen et al., 2026), IDP-to-FDP bootstrap (ACL Findings 2026).
- Video world models / physical interaction benchmarks (NVIDIA PhysicalAI scenes, MOVi-A,
  CLEVRER only if cited in final artifacts).
- Reproducibility/negative-results methodology (NeurIPS D&B guidelines, AI Scientist).

### 3. Problem setup and formalization
- Transition tuple and multi-step window: `T_i=(O_i,A_i,O_{i+1})`, C past, N future.
- Three roles:
  - FDM: (past observations, past actions, future action plan) -> future observations.
  - IDM: all window observations -> future actions.
  - PAM: past actions -> future action plan.
- Explain non-identifiability without future actions and why PAM/action plan is a prior, not a
  learned law by itself.
- Training objectives: SFT CE; reciprocal GRPO-style rewards; why reward and KL reference must
  be separate frozen models; action-conditioned FDM reward for PAM.

### 4. Diagnostic protocol
- Datasets and splits: Dominoes trajectory-isolated train/val/dev, held-out final test; MOVi-A
  smoke subset; exact sizes and time steps.
- Baselines: RAW_COPY, VQ_COPY, GT_VQ_RECONSTRUCTION; teacher-forced vs free-running.
- Metrics: global/motion PSNR, SSIM, LPIPS; token agreement and horizon-change counts; paired
  trajectory/scene bootstrap; valid/blank/corrupt/collapse screens.
- Failure gates: motion gain vs VQ copy; calibration vs source copy; format-only vs known-label
  physical metrics; leak/split guard.
- Implementation invariants: canonical prompts, one `<eoi>` per frame, no test split access,
  only-grow token embeddings.

### 5. Results
- Table 1: sparse/dense historical windows + copy baselines (E1).
- Table 2: gated latent-dynamics pilot vs source copy (E2).
- Table 3: overfit vs validation/test dissociation (E3/E4).
- Figure 1 (conceptual): diagnostic ladder from token loss to physical behavior.
- Figure 2 (data pending): token-change distribution / horizon staticness.
- Text finding: condition interventions show sensitivity but not correct use; 2-trajectory
  diagnostics only.
- Subsection: weak IDM/PAM supervision failure (E6) and large fit-holdout gap.

### 6. Reproducible three-body framework and audit checklist
- Canonical window schema and prompt formats (E8).
- Role-specific reward routing and explicit reward/ref model resolution.
- FDM token generation with per-frame `<eoi>`; PAM plan -> FDM closed-loop rollout.
- Evaluation outputs grouped by task and split; exact command references.
- Table mapping components to tests/smoke status.
- Explicitly state what is untrained/untested (PENDING P1-P7).

### 7. Discussion and limitations
- What the negative results do and do not establish.
- Why token-level motion is hard under VQ tokenization and low-motion datasets.
- Single seed, reused dev, small val/dev, 2-trajectory interventions.
- Shared read-only permissions prevented access to later Oct/Nov runs; excluded from claims.
- No trained PAM or three-body checkpoint; no physical accuracy labels (>99% unknown).
- Compute constraints; full 7B training/ablations are future work.
- Venue strategy: D&B/audit track or arXiv now; main-track method paper only after pending
  multi-seed positive evidence.

### 8. Conclusion
- Restate diagnostic contribution and minimal evidence bar for future latent-action physical
  world models.

### Appendix
- A. Formal details and window identities.
- B. Prompt templates and token accounting.
- C. Dataset statistics and split rules.
- D. Exact evidence tables / artifact paths.
- E. Reproducibility commands and test list.
- F. NeurIPS checklist with honest `n/a`/`no` justifications.

## Figure plan

1. **Fig. 1 (method/diagnostic overview)**: transition window `O_s ... O_{s+C+N}` with roles
   FDM/IDM/PAM and the diagnostic ladder (TF loss -> free-running rollout -> token audit ->
   physical/state metrics).
2. **Fig. 2 (copy collapse)**: scatter/bar of source agreement and predicted horizon change vs
   ground-truth token change for SPARSE/DENSE, plus source-copy baseline (from E1). Generate
   from `RESULTS.json` only.
3. **Fig. 3 (overfit dissociation)**: train vs val CE / motion LPIPS before-after 8-trajectory
   overfit (E3) and 32-sample FDM validation/test loss (E4). Mark single seed.
4. **Fig. 4 (PAM/IDM reliability)**: fit vs holdout/val/dev ranking accuracy and weak-reference
   caveat (E6). Optional if space; can move to appendix.
5. **Fig. 5 (three-body framework)**: canonical role interfaces, `future_action_plan`,
   reward/ref routing, split guard, rollout. Implementation diagram, not a result.

## Claims we must NOT make

- That three-body SWIRL improves physical prediction (not run).
- That the model has learned physical laws, object identity, contacts, or gravity.
- That token validity / low CE / exact JSON format demonstrates world-model capability.
- That single-seed reused-dev null results prove impossibility.
- That unreadable Oct/Nov results or the latest non-decreasing loss are part of the paper.
- That the vocabulary bug or our code fixes explain all earlier negative results.
