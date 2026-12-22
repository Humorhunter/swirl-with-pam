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

The three-body (FDM/IDM/PAM) trajectory implementation has passed unit tests and real-data
smoke tests, but there is no trained PAM checkpoint and no completed three-body ablation.

### Viable paper tracks

| Track | Claim | Venue fit | Status |
|---|---|---|---|
| A. Diagnostic / negative-results paper | Why state-only latent-action visual world models fail to produce physical motion, and how to measure it honestly | NeurIPS Datasets & Benchmarks (Reproducibility, Auditing, and Stress-Testing), ICLR/ICML workshops, arXiv | Supportable now with caveats |
| B. Method paper | Three-body mutual training with PAM improves multi-step physical prediction over paired baselines | NeurIPS/ICLR/CVPR main track | Not yet supportable; requires held-out multi-seed gains |
| C. Hybrid | Diagnostic protocol + proposed three-body framework + preliminary engineering validation | arXiv now; extend to Track B only if experiments pass gates | Best current draft strategy |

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
- The story is explicitly a method/protocol paper with pending empirical claims unless positive results clear the gates.
