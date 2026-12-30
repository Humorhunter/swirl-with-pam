# Paper outline: method-first PAM manuscript

## Title

**PAM: Predictive Action Models as Physics-Consistent Latent Priors for Video World Models**

## One-sentence thesis

A history-conditioned predictive action model (PAM) is the latent action prior in a joint
variational forward/inverse dynamics model; its mathematical role and staged evaluation
protocol are supported, while trained role diagnostics show promising supervised plan ranking
but a failed frozen-FDM reward audit. Positive PAM/three-body empirical claims therefore
remain blocked by explicit gates.

## Contribution claims

| Claim | Support in current manuscript | Scope / wording |
|---|---|---|
| C1. PAM can be a latent-variable prior, not merely an auxiliary text head. | ELBO (Eq. 8), posterior identity (Eq. 9), conditional-MI lower bound (Eq. 10). | Mathematical derivation; no trained gain claimed. |
| C2. PAM reweights ambiguous plans by history regularities. | Proposition 1 and KL/posterior decomposition. | Provable prior reweighting; cannot create support absent from data or likelihood. |
| C3. Reciprocal GRPO rewards can be tied to ELBO and MI bounds. | FDM reward (Eq. 11), IDM reward (Eq. 12), PAM distillation/GRPO rewards (Eqs. 13--14), GRPO objective (Eq. 15); staged code/configs and gate design; v3 G2 audit (E23); G4 rev2 status snapshots (E24/E26/E27). | Derivation and pre-registered protocol; G2 passes under v3 with 3/3 seeds passing; G4 three-body GRPO training is 9/9 complete and validation evaluation is running with no evaluated outcome yet, so no GRPO/three-body claim. |
| C4. Token fit, format success, and supervised ranking alone can hide copy collapse or reward failure. | Diagnostics E1--E9, E11, E13--E15, E17; negative FDM reward audit E14 and partial IDM diagnostic E17. | Scoped to readable Dominoes/physics audits and role-SFT validation diagnostics; not universal impossibility claims. |
| C5. A reproducible framework and pre-registered evaluation are necessary before claiming gain. | Canonical windows/prompts, 241 passing local tests, passed primary/grid data audits (E16), split guard, reward/reference separation, closed-loop rollout evaluator, frozen G4 rev2 protocol/status and validation-only queue (E24/E27). | Engineering readiness plus completed role-SFT diagnostics, v3 G2 pass, complete G4 training, and running validation evaluation; no positive PAM/three-body result claimed. |

## Section plan (current main.tex)

1. **Introduction** — motivation, latent-plan ambiguity, copy-collapse and label pitfalls,
   contributions, explicit method/protocol/diagnostic status (nine role SFTs complete; G2
   passes under v3 while initial/v1/v2 audits failed).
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
   evaluation metrics and trajectory-level bootstrap; reward-gate failure as motivating case.
5. **Experimental Protocol** — primary `(3,2)` data and splits, sensitivity data grids,
   arm/ablation matrix, hypotheses H1--H4 with pre-registered gates, statistical analysis,
   gate figure, and staged execution from audit to locked test.
6. **Empirical Status and Diagnostic Evidence** — honest summary of:
   - loss-vs-rollout dissociation and physical-label unavailability;
   - nine locked role-SFTs and their validation CE (no test);
   - completed PAM plan-ranking across three seeds (E15), clearly scoped as supervised
     teacher-forced ranking;
   - failed frozen FDM reward audits across all seeds (E11/E14), establishing initial G2
     failure;
   - initial and v1/v2 frozen FDM reward audits fail Gate G2; a fresh frozen v3 protocol
     (E23) with schema-valid static-JSON controls and a CE-anchored ordinal triplet objective
     passes every common and nested check in all three seeds (256/256 nested-order wins per
     seed), so G2 passes under v3; frozen G4 rev2 then launched nine three-body GRPO
     arm-seed jobs; all 9/9 training-complete at 2026-12-30T02:15Z and the validation-only
     queue started (E27), with no evaluated outcome or gate report yet;
   - IDM seeds 42--44 merged diagnostics with 128-token generation-cap caveat (E17/E19);
     queued corrected-256 and closed-loop diagnostics were cancelled, so no untruncated
     result exists;
   - software/data readiness (241 tests; E16 grids are data-only; E24/E26/E27 snapshots).
7. **Limitations** — prior cannot create evidence, failed initial/v1/v2 FDM reward
   conditioning, missing physical labels, truncated evaluation protocol, role-SFT diagnostics
   not closed-loop three-body, zero-variance G4 reward groups, excluded unreadable artifacts.
8. **Conclusion** — method plus diagnostic evidence; initial/v1/v2 reward audits failed G2,
   but the frozen v3 CE-anchored ordinal triplet protocol passes all common and nested checks
   in all three seeds (E23). G4 three-body GRPO is 9/9 training-complete and validation
   evaluation has started, but no evaluation result exists; H3/H4 remain pending, and no
   positive PAM/three-body/physical claim is made.
9. **Appendix** — prompt/label/reward contract; posterior and MI derivations; reproducibility
   commands and 241-test status; evidence summary table; NeurIPS checklist notes.

## Claims we must NOT make

- That three-body SWIRL/PAM improves physical prediction or video quality; G4 training is
  complete for 9/9 jobs but no arm is evaluated yet. Gate G2 passes under v3, but no
  downstream outcome exists.
- That PAM GRPO reward conditioning, closed-loop PAM-to-FDM rollout gain, or C/N sensitivity
  has been demonstrated; only data readiness and role-SFT diagnostics exist.
- That the model has learned physical laws, object identity, contacts, or gravity from token
  loss, format accuracy, or PAM prior likelihood alone.
- That token validity or low teacher-forced CE establishes world-model capability.
- That free-running IDM exact match from the 128-token-capped run establishes plan-recovery
  failure; the cap is shorter than mean target length (~227.7 tokens).
- That single-seed reused-dev diagnostics prove universal impossibility.
- That inaccessible October/November shared results support any claim.
- That PAM's prior can recover physical information absent from the likelihood or data.
