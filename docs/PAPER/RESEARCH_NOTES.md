# Paper research notes (2026-12-19)

Scope: top-conference paper structure, related latent-action world-model work, and
auto-research workflow patterns relevant to the SWIRL multi-step physical-dynamics project.
All URLs and claims below were checked on 2026-12-19 unless marked otherwise.

## 1. Venue and paper-type decision

### What the evidence can support now

The verified experiments are diagnostic and mostly negative:

- Teacher-forced loss decreases while free-running generation remains near copy of the last frame.
- Dense history, gated latent dynamics, and sparse/dense paired tests show no clear motion gain.
- Small-sample FDM/IDM overfitting succeeds numerically, but validation/test and physical
  validity do not.
- Several interface, label, leakage, and token-accounting failures are reproducible.

Status update (2026-12-26): nine locked role-SFT checkpoints and primary/grid data audits
exist. Supervised PAM ranking is a positive diagnostic on validation (E15); initial and
v1/v2 frozen FDM reward audits fail Gate G2, but the frozen v3 CE-anchored ordinal triplet
protocol passes all common and nested checks in all three seeds (E23). IDM free-run evaluation
is partial and 128-token-capped (E17), and there is still no trained three-body/GRPO
checkpoint or positive three-body ablation.

### Viable paper tracks

| Track | Claim | Venue fit | Status |
|---|---|---|---|
| A. Diagnostic / negative-results paper | Why state-only latent-action visual world models fail to produce physical motion, and how to measure it honestly | NeurIPS Datasets & Benchmarks (Reproducibility, Auditing, and Stress-Testing), ICLR/ICML workshops, arXiv | Supportable now, now including role-SFT, failed initial/v1/v2 G2 evidence, and the v3 G2 pass with caveats |
| B. Method paper | Three-body mutual training with PAM improves multi-step physical prediction over paired baselines | NeurIPS/ICLR/CVPR main track | Not supportable; G2 passes under v3 but GRPO/three-body and held-out closed-loop gains are missing |
| C. Hybrid | Diagnostic protocol + proposed three-body framework + role-SFT diagnostics | arXiv now; extend to Track B only if downstream gates pass | Best current draft strategy |

Recommendation: write Track C as an honest method/protocol paper with explicitly pending empirical validation. Keep every unsupported
method claim as a clearly marked pending experiment, not as a result. A main-track positive
submission requires the missing PAM/three-body ablations and at least three training seeds.

## 2. Closest related work

### SWIRL (the base framework)

- Yifu Qiu, Zheng Zhao, Waylon Li, Yftah Ziser, Anna Korhonen, Shay B. Cohen, Edoardo M. Ponti.
  "Self-Improving World Modelling with Latent Actions." arXiv:2602.06130 (2026).
  NeurIPS 2026 poster. https://arxiv.org/abs/2602.06130
- Alternates FWM `P_theta(Y|X,Z)` updated by CMI/GRPO with frozen IDM rewards, and IDM
  `Q_phi(Z|X,Y)` updated by ELBO/GRPO with frozen FWM rewards.
- Reported gains: 16% AURORA-Bench, 28% ByteMorph, 16% WorldPredictionBench, 14% StableToolBench.
- Relevance: our work studies the multi-step, continuous-observation, physical-interaction
  extension and documents where the recipe does not transfer.

### Identifiability and latent-action theory

- Sebastien Lachapelle. "On the Identifiability of Latent Action Policies." arXiv:2510.01337
  (2025). Studies determinism, disentanglement, and informativeness of learned action
  representations under an entropy-regularized LAPO objective.
  https://arxiv.org/abs/2510.01337
- Xiangteng Zhang. "On the Identifiability of Controlled World Models." arXiv:2607.22430
  (2026). Gives representation/transition identifiability margins for controlled latent world
  models. https://arxiv.org/abs/2607.22430
- Ruchi Sandilya, Conor M. Liston, Logan Grosenick. "Identifiable World Models from Pretrained
  Diffusion Representations." arXiv:2610.07028 (2026).
  https://arxiv.org/abs/2610.07028
- Use in our paper: motivate why state-only transitions without action excitation are
  non-identifiable; use as related theory, not as a proof we reproduce.

### Latent-action visual world models and failure analysis

- Quentin Garrido, Tushar Nagarajan, Basile Terver, Nicolas Ballas, Yann LeCun, Michael Rabbat.
  "Learning Latent Action World Models in the Wild." PMLR v306 (2026).
  https://proceedings.mlr.press/v306/garrido26a.html
- Jiaheng Chen et al. "ATM: Why Latent World Models Can Fail to Plan." arXiv:2606.09028
  (2026). Introduces action-consistency transfer matrix / Bayes inverse risk; shows predicted
  transitions can be self-decodable yet cross-domain inconsistent.
  https://arxiv.org/abs/2606.09028
- Yifu Qiu, Yftah Ziser, Anna Korhonen, Shay B. Cohen, Edoardo Maria Ponti. "Can VLMs Predict
  Future States? Bootstrapping World Models from Inverse Dynamics." Findings of ACL 2026,
  pp. 35579-35600, DOI 10.18653/v1/2026.findings-acl.1772, arXiv:2506.06006. Reports IDP is
  easier than FDP and can annotate/verify FDP; also notes copying under low temperature or
  ambiguous instructions. https://aclanthology.org/2026.findings-acl.1772/
- Use in our paper: connect copy collapse and self-reward to known identifiability and
  inverse-risk issues; position our diagnostic protocol as complementary.

## 3. Top-conference structure and reporting bar

NeurIPS checklist (https://neurips.cc/public/guides/PaperChecklist) requires:
- claims matched by evidence;
- limitations section and scope discussion;
- reproducibility details (code/data/instructions and exact training setup);
- statistical significance / variance reporting (seeds, CIs, what variability captures);
- compute disclosure (hardware, run time, training vs inference);
- experimental setting, hyperparameters, model selection, and failure cases.

NeurIPS 2026 Evaluations & Datasets reviewer guidelines explicitly value:
- benchmark analysis, stress-testing, reproducibility/auditing studies;
- negative results when "deep and carefully controlled";
- claims independently verifiable; beating a baseline is not required for benchmark/analysis
  papers. https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines

Standard empirical paper skeleton (9-page main body for NeurIPS):
1. Title and abstract
2. Introduction: problem, gap, contributions, headline result
3. Related work
4. Problem formulation and preliminaries
5. Method or diagnostic protocol
6. Experimental setup (data, splits, baselines, metrics, compute)
7. Results (main tables/figures + mechanism/diagnostics)
8. Ablations and failure analysis
9. Discussion and limitations
10. Conclusion
11. References
12. Appendix (proofs, prompts, extra tables, reproducibility commands)
13. NeurIPS paper checklist

Additional structural best practices:
- Put a claim-to-evidence map (section/table/appendix command) in the introduction or appendix.
- Separate training loss from free-running behavioral metrics in every results table.
- Report paired confidence intervals at the correct independent unit (trajectory/scene), not
  pooled image/token counts.
- Include raw-copy and VQ-copy baselines; a "valid image rate" collapse check is not a physical
  quality metric.
- Disclose single-seed, reused-dev, and missing-checkpoint limitations in the main text.

## 4. Auto-research workflow patterns

Sources:
- Chris Lu et al. "Towards end-to-end automation of AI research." Nature (2026).
  https://www.nature.com/articles/s41586-026-10265-5
- "The Agentic Scientist" arXiv:2610.18933 (2026). https://arxiv.org/pdf/2610.18933
- "PaperOrchestra" arXiv:2604.05018 (2026). https://arxiv.org/abs/2604.05018
- "Spark-to-Paper" arXiv:2608.11924 (2026). https://arxiv.org/abs/2608.11924

Common reliable pattern:
1. Idea/hypothesis registry with explicit falsification criteria.
2. Experiment plan frozen before results; artifact staging with metrics/logs/configs.
3. Evidence-to-paper mapping: every number resolves to a canonical JSON/CSV/log, not memory.
4. Section-by-section drafting from verified notes; related-work retrieval with justification.
5. Deterministic checks (numbers, references, LaTeX, claim/source links) followed by an
   independent reviewer-style audit.
6. Revision loop that can narrow or retract claims; stop when evidence cannot support a claim.

Reported failure modes to guard against:
- hallucinated citations or results;
- broken implementations and metric misinterpretation;
- overclaiming from training loss alone;
- repeated experiments that keep rejecting the original thesis without updating the story.

Our adaptation:
- `docs/PAPER/EVIDENCE_LEDGER.md` is the canonical evidence source.
- `docs/PAPER/PAPER_DRAFT.md` and `docs/PAPER/main.tex` may only cite numbers present there.
- Missing experiments are marked `PENDING`; never filled by extrapolation.
- The story is explicitly a method/diagnostic paper until downstream G4/training evidence
  completes; G2 now passes under v3 and G4 is running, but role-SFT/PAM ranking, reward-gate,
  and interim training evidence must remain scoped accordingly and no positive GRPO/three-body
  claim exists.

## 5. Scope update 2026-12-27

- The old role-eval/follow-up queue was cancelled to run the frozen G2 recovery experiment.
  IDM seeds 43/44 merged before cancellation (12,672 records each), but their free-run metrics
  share the 128-token truncation caveat with seed 42; the corrected 256-token and closed-loop
  diagnostics were not executed. Do not report them as pending results that will arrive.
- A frozen, disjoint G2 recovery protocol (`docs/PAPER/G2_RECOVERY_PROTOCOL.md`) replaces the
  earlier plan-to-plan language: 128 untouched validation transitions, nested perturbation
  controls, single action-contrastive intervention at fixed 792-step budget. Results are
  pending; G2 remains failed until all three seeds pass.

### 5.1 Outcome (2026-12-27)

The frozen action-contrastive recovery intervention completed all three seeds and lifted
true-vs-control separation by roughly two orders of magnitude over E14. On the frozen
128-transition nested audit, seeds 42 and 43 pass every check with paired 95% CIs excluding
zero; seed 44 passes every check except strict nested `perturb_1 > perturb_2` (mean gap
`-0.000221`). Because all three seeds were required to pass independently, Gate G2 remains
failed and no GRPO/three-body claims are authorized. This is a strong diagnostic finding:
the auxiliary objective repairs action conditioning in two seeds and nearly does so in the
third, but pre-registered multi-seed reliability is not established. Do not tune on this
confirmation subset; report the near-miss and strict failure.


### 5.2 G2 v3 outcome (2026-12-28)

A fresh frozen v3 protocol with schema-valid static JSON controls and a CE-anchored ordinal
triplet FDM objective passed all common and nested checks in all three seeds (256/256
nested-order wins per seed), so Gate G2 passes under v3; v1 and v2 remain failed. This is a
validation reward-gate result, not a GRPO or three-body gain. No GRPO, closed-loop, or
locked-test run has been executed.

### 5.3 G4 rev2 launch status (2026-12-29)

After G2 passed under v3, frozen G4 revision-2 launched nine three-body GRPO arm-seed jobs
(`two_body`, `no_pam_reward`, `full` x seeds 42--44; 450 optimizer steps each) on
2026-12-28T08:22:35Z. At the 2026-12-29T01:21Z status snapshot (E24), eight jobs are active
with 2,790/4,050 optimizer steps logged and no reported error/OOM, and `full@44` is queued.
No arm has completed, no validation evaluation has launched, and `id_test`/`ood_test` remain
locked. Interim phase telemetry is not a result; occasional zero-variance reward groups
(phase-average up to 0.187) and noisy phase-average rewards are monitoring caveats, not a
basis for mid-run protocol changes or a positive claim.

### 5.4 G4 rev2 status at 2026-12-29T08:00Z (corrected)

Seven of nine G4 jobs had completed all 450 optimizer steps with return code 0 (all three
`two_body`, all three `no_pam_reward`, and `full@42`); `full@43` (422/450, GPU7) and
`full@44` (IDM, Iteration 1/3, 19/50, 69/450, GPU3) were active, with 3,641/4,050 optimizer
steps logged and no reported error/OOM (E25). The original E25 entry misparsed `full@44` as
iteration index 2 / 369 total steps; that was corrected in the ledger and snapshot JSON. No
validation evaluation had launched and `id_test`/`ood_test` remained locked.

### 5.5 G4 rev2 status at 2026-12-29T11:47Z

Eight of nine G4 jobs have completed all 450 optimizer steps with return code 0; `full@43`
finished at `2026-12-29T08:53:44Z`. `full@44` remains active in its second iteration (FDM,
12/50; 162/450), with 3,762/4,050 optimizer steps logged and no reported error/OOM (E26).
A validation-only queue (39 eval stages, 21 gate-required artifacts, 8-way validation shards
for fdm/idm/pam) is deployed and waiting for `full@44`'s final checkpoints. No validation
evaluation has launched, H1--H4 remain unresolved, and `id_test`/`ood_test` remain locked.
Training completion is not evaluation; no positive GRPO/three-body claim is authorized. Do
not adjust G4 mid-run.

### 5.6 G4 rev2 training complete and validation started (2026-12-30T02:15Z)

All nine G4 jobs completed 450/450 optimizer steps with return code 0 by
`2026-12-30T02:15:10Z` (4,050/4,050, no reported error/OOM; `full@44` finished at
02:15:10Z). The validation-only queue verified the final checkpoints, opened its training
wait gate at `02:15:30Z`, and started `eval_pam_full_s42` (plan ranking) at 02:15:30.758Z;
at the 02:15:43Z snapshot one stage was running, 38 were pending, and the gate was pending
(E27). Validation scoring has begun, so the protocol's post-freeze rule now applies: no
changes to hyperparameters, reward definitions, seeds, role initializations, evaluation
seeds, `max_new_tokens`, or metrics. No validation result or gate report exists;
`id_test`/`ood_test` remain locked and no positive GRPO/three-body claim is authorized.
