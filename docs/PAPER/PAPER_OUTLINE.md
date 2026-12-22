# Paper outline: method-first PAM manuscript

## Title

**PAM: Predictive Action Models as Physics-Consistent Latent Priors for Video World Models**

## One-sentence thesis

A history-conditioned predictive action model (PAM) is the latent action prior in a joint
variational forward/inverse dynamics model; coupled with a policy-optimized reciprocal
training scheme and strict data/reward/closed-loop gates, it offers a principled way to make
multi-step video world models motion- and physics-consistent, with positive empirical claims
pending held-out multi-seed validation.

## Contribution claims

| Claim | Support in current manuscript | Scope / wording |
|---|---|---|
| C1. PAM can be a latent-variable prior, not merely an auxiliary text head. | ELBO (Eq. 8), posterior identity (Eq. 9), conditional-MI lower bound (Eq. 10). | Mathematical derivation; no trained gain claimed. |
| C2. PAM reweights ambiguous plans by history regularities. | Proposition 1 and KL/posterior decomposition. | Provable prior reweighting; cannot create support absent from data or likelihood. |
| C3. Reciprocal GRPO rewards can be tied to ELBO and MI bounds. | FDM reward (Eq. 11), IDM reward (Eq. 12), PAM distillation/GRPO rewards (Eqs. 13--14), GRPO objective (Eq. 15). | Derivation plus staged protocol; H1--H4 pending. |
| C4. Token fit and format success can hide copy collapse or unverified labels. | Diagnostic evidence in E1--E9 and Appendix D table. | Scoped to readable Dominoes/physics audits, single seed and reused dev; motivates gates. |
| C5. A reproducible framework and pre-registered evaluation are necessary before claiming gain. | Canonical windows/prompts, 207 passing local tests, split guard, reward/reference separation, closed-loop rollout evaluator. | Engineering readiness only; no positive PAM/three-body result claimed. |

## Section plan (current main.tex)

1. **Introduction** — motivation, latent-plan ambiguity, copy-collapse and label pitfalls,
   contributions, explicit method/protocol status.
2. **Related Work** — SWIRL/self-improving latent-action world models, identifiability and
   controlled world models, latent-action video/planning, physical interaction video.
3. **Method: PAM as a Latent Action Prior**
   - transition-window convention and three conditional distributions FDM/IDM/PAM;
   - architecture figure and why a separate history prior is needed;
   - explicit assumptions A1--A4 and scope;
   - ELBO and joint KL objective;
   - posterior reweighting identity and limits;
   - conditional mutual information lower bound and reciprocal FDM reward;
   - IDM reward, PAM posterior distillation and reciprocal PAM GRPO reward;
   - GRPO instantiation with frozen scorer/reference separation;
   - prior-reweighting proposition.
4. **Failure Modes and Guardrails** — physical/RGB alignment, split/future leakage, token
   accounting, canonical prompts, reward monotonicity/variance/hacking checks, copy-aware
   evaluation metrics and trajectory-level bootstrap.
5. **Experimental Protocol** — data and splits, arm/ablation matrix, hypotheses H1--H4 with
   pre-registered gates, statistical analysis, gate figure, and five-stage execution from audit
   to locked test.
6. **Empirical Status and Diagnostic Evidence** — honest summary of readable loss-vs-rollout
   dissociation, diagnostic-gap figure, label unavailability, software readiness, and pending
   H1--H4.
7. **Limitations** — prior cannot create evidence, reward gaming risk, missing physical labels,
   single-seed diagnostics, excluded unreadable artifacts, no trained three-body checkpoint.
8. **Conclusion** — method and falsifiable path to empirical validation.
9. **Appendix** — prompt/label/reward contract; posterior and MI derivations; reproducibility
   commands; local evidence summary; NeurIPS checklist notes.

## Claims we must NOT make

- That three-body SWIRL/PAM improves physical prediction or video quality; no trained
  multi-seed checkpoint exists in readable local artifacts (H1--H4 pending).
- That the model has learned physical laws, object identity, contacts, or gravity from token
  loss, format accuracy, or PAM prior likelihood alone.
- That token validity or low teacher-forced CE establishes world-model capability.
- That single-seed reused-dev null diagnostics prove universal impossibility.
- That inaccessible October/November shared results support any claim.
- That PAM's prior can recover physical information absent from the likelihood or data.
