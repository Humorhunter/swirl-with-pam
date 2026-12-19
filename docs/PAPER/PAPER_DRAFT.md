# Beyond Falling Loss: Diagnosing Copy Collapse and Interface Failures in Latent-Action Visual World Models

*Draft for arXiv / diagnostic benchmark track. All numbers are traced to `docs/PAPER/EVIDENCE_LEDGER.md`.*

## Abstract

Latent-action world models promise to learn dynamics from state-only videos by alternating
forward dynamics, inverse dynamics, and action priors. Yet on multi-step synthetic physical
interaction scenes we observe a persistent dissociation: teacher-forced cross-entropy can fall
sharply while free-running rollouts remain nearly static copies of the last observation. We
report a controlled diagnostic study of a SWIRL-style forward/inverse dynamics adaptation built
on Liquid-7B with VQ image tokens on Dominoes and MOVi-A. Using trajectory-isolated splits,
RAW_COPY/VQ_COPY/GT_VQ_RECONSTRUCTION baselines, trajectory-level paired bootstrap, and
token-change audits, we isolate four failure sources: (i) copy collapse hidden by aggregate
image metrics, (ii) no clear motion gain from denser history or gated latent dynamics,
(iii) overfitting that satisfies token or format losses without physical capability, and
(iv) data and interface pitfalls including future-action leakage, absent mechanism labels,
VQ vocabulary truncation, and missing per-frame EOI accounting. On the paired Dominoes
development set, dense versus sparse history changes motion LPIPS by -0.00099 (95% CI
[-0.00261, 0.00054]), while models copy 98--99% of last-frame tokens and change only
0.125--0.438 tokens across horizons versus 137.56 tokens in ground truth. We provide an
evidence-gated diagnostic protocol and a reproducible three-body (FDM/IDM/PAM) trajectory
framework with canonical prompts, split guards, reward/reference separation, and closed-loop
rollout evaluation. The framework passes 54 unit tests and a real-model smoke test, but we do
not claim a trained three-body gain; we specify the experiments required to support one.

## 1. Introduction

World models that predict future observations under actions are a central component of
planning and physical reasoning. Learning them typically requires action-labeled trajectories,
which are expensive or unavailable in video. SWIRL [Qiu et al., 2026] addresses this by treating
actions as latent variables and alternating between a forward world model (FWM)
`P_theta(Y | X, Z)` and an inverse dynamics model (IDM) `Q_phi(Z | X, Y)` with reciprocal
log-likelihood rewards optimized by GRPO. It reports gains on AURORA-Bench, ByteMorph,
WorldPredictionBench, and StableToolBench.

Extending the recipe to multi-step physical interaction video raises problems that are not
settled by single-step or language-conditioned success. Observations are high-dimensional VQ
token sequences; the scene is mostly static; the latent action has many confounders; and
free-running generation compounds errors over frames. A model can obtain low teacher-forced
cross-entropy by learning a strong copy prior while failing to produce the very motion that
motivates a world model. Aggregate PSNR, SSIM, LPIPS, token validity, or a low training loss can
all hide this failure.

This paper asks a narrower, evidence-first question: **when a latent-action visual world model
is trained on multi-step physical interaction scenes, what can we actually conclude from its
losses and generations, and which failures must be ruled out before claiming physical
dynamics?** We study this question with controlled diagnostics on Dominoes and MOVi-A, using
trajectory-isolated splits, copy baselines with the same codec path, token-change audits, and
paired confidence intervals. We then translate the lessons into a reproducible three-body
trajectory framework.

Our contributions are:

1. **A diagnostic protocol that separates fitting from behavior.** We pair teacher-forced CE
   with free-running rollouts, RAW_COPY and VQ_COPY controls, trajectory-level paired
   bootstrap, and token-level source/target/horizon audits. On Dominoes, this exposes copy
   collapse that aggregate image metrics conceal.
2. **Controlled negative evidence on history and latent-dynamics modules.** Denser historical
   frames and a gated latent-dynamics module do not yield a clear motion gain over their paired
   baselines; both remain worse than source-copy on motion LPIPS in the tested development
   setting.
3. **An audit of supervision and interface failure modes.** We document split merging and
   future-action label leakage, the near-absence of known mechanism labels, the gap between
   weak-reference IDM ranking and independent physical accuracy, a prefix-conditioning failure
   in a MOVi-A pilot, and two implementation pitfalls: shrinking the 264,192-row VQ vocabulary
   to the 256,000-token text tokenizer, and omitting per-frame end-of-image accounting.
4. **A reproducible three-body schema and evaluation interface.** We specify canonical
   window/task definitions (FDM, IDM, PAM), prompt and label invariants, split guards, explicit
   reward-versus-reference checkpoints, action-conditioned FDM reward for PAM, and a
   PAM-to-FDM rollout evaluator. The implementation passes 54 unit tests and a real-model
   smoke test; trained three-body results remain pending.

We deliberately frame this version as a diagnostic and framework paper. Our evidence supports
negative and mechanistic claims; it does not support a claim that three-body mutual training
improves physical prediction. Section 7 lists the gates that such a claim would need to pass.

## 2. Related work

**Latent-action world models.** SWIRL [Qiu et al., 2026] alternates FWM and IDM updates using
the frozen opposite model as a reward. Its FWM phase maximizes a variational lower bound on the
conditional mutual information between latent actions and generated futures; its IDM phase
maximizes an ELBO over latent actions. Both are optimized with GRPO. We study the multi-step
physical-video extension of this recipe rather than re-evaluating the original benchmarks.

**Identifiability of latent actions and dynamics.** Lachapelle [2025] formalizes desiderata
for latent action policies (determinism, disentanglement, informativeness) and proves
identifiability under continuity, injectivity, and support assumptions for an
entropy-regularized objective. Zhang [2026] gives representation and transition identifiability
conditions for controlled latent world models and characterizes prediction margins in terms of
conditional action excitation. Our empirical failures are consistent with these concerns: when
action effects are weak, confounded, or not present in the training signal, a low prediction
loss can coexist with an unidentifiable or degenerate latent action.

**Latent-action and inverse-dynamics world models.** Garrido et al. [2026] study learning
latent action world models from in-the-wild videos. Chen et al. [2026] argue that accurate
latent prediction can still fail at planning because predicted transitions become self-decodable
without matching real transition structure, and propose an action-consistency transfer
diagnostic. Findings of ACL 2026 report an inverse-dynamics-versus-forward-dynamics asymmetry
for VLMs: captioning transitions is easier than generating future frames, and IDP can be used
to annotate or verify FDP. Our experiments exhibit a related asymmetry: IDM format fit and
token-level CE can improve while the forward generator remains a copy model.

**Physical interaction datasets.** We use the NVIDIA PhysicalAI-WorldModel-Synthetic-Physical-
Interaction-Scenes Dominoes videos and MOVi-A. The Dominoes data provide RGB video and physical
simulation fields; our main results use only RGB and time information, with future frames as
supervision. The physical labels are not reliable training targets in our pipeline because more
than 99% of mechanism labels are `unknown` (Section 5.4).

## 3. Problem formulation

Let a trajectory be a sequence of observations and actions. A transition is

```
T_i = (O_i, A_i, O_{i+1}),
```

where `A_i` is the action taking `O_i` to `O_{i+1}`. A window with `C` past transitions and `N`
future transitions starts at `s` and contains:

- observations `O_s ... O_{s+C+N}` (C+N+1 frames);
- actions `A_s ... A_{s+C+N-1}` (C+N actions);
- past observations `O_s ... O_{s+C}` and past actions `A_s ... A_{s+C-1}`;
- future observations `O_{s+C+1} ... O_{s+C+N}` and future actions
  `A_{s+C} ... A_{s+C+N-1}`.

We define three roles:

```
FDM: (O_s..O_{s+C}, A_s..A_{s+C-1}, A_{s+C}..A_{s+C+N-1}) -> O_{s+C+1}..O_{s+C+N}
IDM: (O_s..O_{s+C+N})                                      -> A_{s+C}..A_{s+C+N-1}
PAM: (A_s..A_{s+C-1})                                      -> A_{s+C}..A_{s+C+N-1}
```

The FDM receives the future action plan and predicts future observations. The IDM maps the
entire observation window to future actions. The PAM maps action history to a future action
plan. Without a future action plan, multi-frame FDM prediction is underdetermined; therefore
PAM's output is a prior, not evidence of a learned physical law. All three tasks share the same
`transition_id`, `run_id`, `split`, and window boundaries. Windows cannot cross splits, and
future frames must start at `O_{s+C+1}` rather than repeat a context frame.

For SFT, FDM labels are future image tokens with one `<eoi>` per frame; IDM and PAM labels are
action tokens with an EOS terminator. Prompt and boundary tokens are masked. For reciprocal
training, the policy reward must come from a frozen model distinct from the policy, and the KL
reference must be resolved separately from the reward model. We make `allow_self_reward`
explicit so that legacy scripts cannot silently use the same model as policy and reward.

## 4. Diagnostic protocol

### 4.1 Data and splits

Our main Dominoes experiments use trajectory-isolated splits. In the finalized SFT audit, the
dataset contains 6,336 train trajectories (50,688 single-step frame pairs), 792 validation
trajectories (6,336 pairs), and 1,651 test trajectories (13,208 pairs). Frame pairs are 0.5 s
apart at 30 FPS; the primary temporal experiments use 3 historical frames and 2 future frames.
Early pilot experiments used 256 train / 32 val / 16 dev trajectories and 2,048 training
window exposures with a single training seed. The development split was reused during method
development and is not a blind test set. The final ID/OOD test split was left untouched.

The MOVi-A diagnostic uses a fixed 8-train / 2-tuning-val scene window at 12 FPS, with VQ
image tokens and 8 optimizer steps per group. It is an engineering and content-gate check, not
a generalization experiment.

### 4.2 Baselines and metrics

Pixel metrics alone can reward copying the last input. We therefore report:

- **RAW_COPY**: copy the last input RGB frame;
- **VQ_COPY**: copy the last input VQ tokens and decode them, matching the model's codec path;
- **GT_VQ_RECONSTRUCTION**: encode and decode the true future frame, measuring codec loss;
- **global** PSNR/SSIM/LPIPS;
- **motion** PSNR/SSIM/LPIPS on a fixed RGB-change mask derived from the last input and the true
  future frame;
- **background** LPIPS;
- **token audits**: source agreement with the last input, agreement with the target, predicted
  horizon change tokens, and ground-truth horizon change tokens.

Image metrics average the two future horizons per trajectory before aggregation. Paired
bootstrap uses 2,000 resamples at the trajectory/scene level and stratifies ID/OOD when
specified. The final results use one training seed; generation seeds are fixed and are not
treated as training-seed variance. Valid-image, blank/corrupt, and collapse-screen rates are
reported only as integrity checks, not as evidence of physical correctness.

### 4.3 Gates

For a learned predictor, a motion claim requires that it beat VQ_COPY on the motion metric with
a paired 95% CI excluding zero, while not being explained by source copying. A physical claim
additionally requires a reliable state/object/contact evaluation; token loss, JSON validity, or
low global error cannot substitute. A three-body method claim requires multi-seed held-out
improvements over paired ablations (Section 7).

## 5. Empirical findings

### 5.1 Falling teacher-forced loss can hide copy collapse

In an eight-trajectory overfit diagnostic, the gated model's teacher-forced global CE fell from
0.83111 to 0.00686 and motion CE from 3.76637 to 0.02577. Yet on validation, global CE rose from
1.15315 to 1.92908 and motion CE from 4.49580 to 6.92440; validation generated motion LPIPS
barely moved (0.51694 to 0.51611). On the training trajectories, generated motion LPIPS improved
from 0.38863 to 0.14135, but token agreement with the input rose to 94.946% on validation.

The larger paired Dominoes experiment shows the same pattern. Sparse and dense-history models
both achieve valid images and reduce teacher-forced loss, but generate only 0.125 and 0.4375
changed tokens between the two predicted horizons, compared with 137.5625 in the ground truth.
Their output agrees with the last input on 98.97% and 98.23% of tokens, respectively. Aggregate
global LPIPS (0.1631 and 0.1627) is roughly at the codec-copy level (0.1630), while raw copying
is much better globally (0.0197). This is a copy-collapse regime, not evidence of predicted
motion.

### 5.2 More history and gated latent dynamics do not produce a clear motion gain

Table 1 reports the paired sparse/dense comparison on the reused development set. Denser
history changes global LPIPS by -0.00034 (95% CI [-0.00098, 0.00034]) and motion LPIPS by
-0.00099 (95% CI [-0.00261, 0.00054]); motion SSIM slightly decreases (-0.00201, 95% CI
[-0.00403, -0.00045]). Neither model beats RAW_COPY or even VQ_COPY on motion LPIPS in a way
that supports a motion-prediction claim.

**Table 1. Dominoes sparse/dense paired test (single training seed; reused dev split; horizons
averaged per scene).**

| Method | Global PSNR | Global SSIM | Global LPIPS | Motion PSNR | Motion SSIM | Motion LPIPS | Bg LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPARSE | 22.7215 | 0.5537 | 0.1631 | 10.9961 | 0.1872 | 0.3033 | 0.1603 |
| DENSE | 22.7254 | 0.5535 | 0.1627 | 11.0054 | 0.1852 | 0.3024 | 0.1600 |
| RAW_COPY | 34.4926 | 0.9788 | 0.0197 | 11.1295 | 0.2242 | 0.2390 | 0.0160 |
| VQ_COPY | 22.7156 | 0.5532 | 0.1630 | 11.0117 | 0.1871 | 0.3046 | 0.1602 |
| GT_VQ_RECON | 23.7878 | 0.5634 | 0.1514 | 18.9564 | 0.6117 | 0.1308 | 0.1516 |

![Copy collapse and motion baselines](figures/fig1_copy_collapse.png)

*Figure 1. Dominoes paired development audit (single training seed): motion LPIPS versus copy
controls, and near-zero predicted horizon change compared with ground truth.*

**Table 2. Gated latent-dynamics pilot on 16 development trajectories (single seed).**

| Group | Global LPIPS | Motion LPIPS | Motion SSIM | Bg LPIPS |
|---|---:|---:|---:|---:|
| B-SEQ | 0.1913 | 0.4168 | 0.1359 | 0.1757 |
| G-BASE | 0.1912 | 0.4168 | 0.1359 | 0.1757 |
| G-DYN | 0.1912 | 0.4168 | 0.1359 | 0.1757 |
| SOURCE-COPY | 0.0738 | 0.3716 | 0.1863 | 0.0535 |

In the gated pilot, G-DYN versus B-SEQ changes motion LPIPS by -2.76e-5 (95% CI
[-1.57e-4, 1.04e-4]) and G-DYN versus G-BASE by +3.17e-5 (95% CI
[-6.67e-5, 1.40e-4]). Both latent-dynamics variants remain substantially worse than
source-copy on motion LPIPS (G-DYN - SOURCE-COPY = +0.04516, 95% CI
[+0.03201, +0.05835]). Thus a latent state or dynamics prior alone, with only RGB-derived
visual-state supervision, is insufficient in this setting.

![Gated pilot](figures/fig3_gated_pilot.png)

*Figure 2. Gated latent-dynamics pilot on 16 development trajectories: B-SEQ, G-BASE, G-DYN,
and SOURCE-COPY.*

### 5.3 Small-sample fit and format accuracy do not establish physical capability

The FDM 32-sample diagnostic reduces fixed-train token loss from 1.255 to 0.939 after 200
steps and to 0.055 after 300 more steps, a 95.6% reduction from the base model. However,
validation loss is 1.855 and the fixed four-trajectory test loss is 1.687, worse than the
1.227 baseline. Qualitative inspection still shows object-position and identity errors.

![Overfit dissociation](figures/fig2_overfit_dissociation.png)

*Figure 3. Eight-trajectory overfit diagnosis: teacher-forced CE drops on train and rises on
validation, while generated motion LPIPS barely changes on validation (E3).*

The IDM diagnostic shows a parallel dissociation. Starting from 28.1% JSON exact match and
71.9% invalid format on 32 samples, continued training reaches 100% exact match and 0% invalid
format with a train token loss of 1.55e-5. But all 32 labels are `unknown`; mechanism accuracy,
intervention F1, direction, and target accuracy are undefined (`null`). In the full Dominoes
audit, 50,261 of 50,688 train frame pairs (99.16%) have unknown mechanism labels. Format
overfitting therefore passes while physical supervision and capability do not.

In a separate 128-trajectory paired dev test, the M1 method performs worse than B1 on motion
LPIPS (M1 - B1 = +0.04965, 95% CI [+0.03722, +0.06390]), while source-copy has lower motion
LPIPS than both. The preregistered gate fails and no pilot is authorized.

### 5.4 Conditioning sensitivity is not correct conditioning

Interventions show that the models react to input changes, but they also expose how weak and
unreliable that conditioning is. On two validation trajectories, reversing history changes
1,528 of 4,096 tokens, but repeating the last frame changes only 42 tokens; turning a gate off
changes only 2 tokens in the attribution audit. In the sparse/dense model audit, swapping older
frames changes 67--82 tokens and repeating the last frame changes 42--103 tokens. These are
small diagnostic samples, not dev performance, but they show why an intervention effect cannot
be reported as correct use of history.

The MOVi-A prefix smoke illustrates a conditioning failure: in scene 3017, the physics-prefix
groups lose objects, removing the prefix restores them, and adding the prefix to the
sequence-only baseline makes objects disappear. The engineering pipeline completes, but the
content gate fails; no learned-motion claim is made.

### 5.5 Weak supervision for IDM and PAM

A first visual-point IDM defines 160 tracks over 32 train and 8 validation scenes; 272 of 320
point-time entries have tracking support and 48 are unknown. After 128 updates, posterior CE
falls from 2.159 to 0.302 and causal CE from 2.012 to 0.282, but weak-reference ranking
accuracy reaches only 0.55 for both interfaces, and independent physical accuracy is `null`.
The representation is explicitly not object identity, pose, contact, or world dynamics.

The PAM ranking repair illustrates a related overfitting risk: ranking true motion over copying
reaches 118/118 on the fit set but only 14/28 on the train holdout, 17/30 on validation, and
7/11 on development. This is not a basis for a physical reward or GRPO run.

![PAM ranking](figures/fig4_pam_ranking.png)

*Figure 4. PAM ranking repair: fit-set separation does not transfer to train holdout,
validation, or development splits.*

## 6. A reproducible three-body framework

The diagnostic findings motivate a framework with explicit invariants rather than silent
fallbacks. The implementation in this repository has three parts.

**Canonical data and prompts.** `src/data/trajectory_windows.py` builds contiguous windows from
one split with a shared `transition_id`. `src/data/trajectory_prompts.py` renders FDM, IDM, and
PAM prompts and appends one `<eoi>` per future frame. `scripts/build_trajectory_data.py` and
`scripts/build_sft_data.py` use the same convention. A split guard rejects `id_test`/`ood_test`
paths during training. The real-data smoke builds 8 windows from 2 runs; `future_image_ids`
has length 2,050 = 2 x 1,025 and the FDM SFT labels include the per-frame `<eoi>`.

**Explicit reward and reference resolution.** `src/grpo/checkpoints.py` resolves the policy,
reward, and reference checkpoints explicitly. `src/grpo/fdm_reward.py` implements an
action-conditioned FDM reward that scores a PAM-generated action plan against the true future
frames; `src/grpo/pam_module.py` keeps true-prior and generated-action scoring distinct. The
standalone GRPO entrypoints and the three-body scheduler resolve separate reward and reference
models, and legacy scripts set `--allow_self_reward True` explicitly if they rely on the old
behavior. This is an engineering precondition for a valid reciprocal signal, not evidence that
the signal is informative.

**Token accounting and rollout evaluation.** `src/grpo/logits.py` uses a stateful
`FrameEoiLogitsProcessor` so the image-token constraint and `<eoi>` are applied at the correct
step. `src/utils.py::ensure_token_embeddings` only grows the embedding matrix: Liquid-7B has a
264,192-row model vocabulary while the text tokenizer has 256,000 tokens; shrinking the matrix
removed VQ image rows and caused a CUDA index failure. `scripts/evaluate_trajectory.py` and
`src/inference/trajectory_rollout.py` evaluate token metrics and a closed-loop PAM-to-FDM
rollout, with optional VQ-decoded PSNR/SSIM. The current suite passes 54 tests and a real-model
FDM smoke generation. An untrained PAM emits an empty plan, so action metrics are zero; this is
model behavior, not a script exception.

We emphasize the boundary: the framework is code- and smoke-validated, not scientifically
validated as a three-body learner. No trained PAM or three-body checkpoint is available in the
tested artifact location.

## 7. What would count as positive evidence

A method claim for three-body mutual training should clear the following gates:

1. **Reward validity.** On held-out transitions, the action-conditioned FDM reward scores the
   true action plan above copy/no-op and shuffled plans, with nonzero batch variance and with
   reward and reference models explicitly separated.
2. **Closed-loop behavior.** PAM-to-FDM rollouts improve action and image metrics over matched
   static-plan and true-plan controls with trajectory-level confidence intervals.
3. **Ablation separation.** Full three-body training beats FDM-only, IDM-only, two-body, and
   no-PAM-reward variants on the same held-out split with frozen hyperparameters.
4. **Multi-seed stability.** At least three training seeds show the same direction, and the
   final test split is never used for model selection.
5. **Physical metrics.** Where physical state labels are available, object identity, motion
   direction, contact order, and final configuration are evaluated; token loss and format
   validity are not counted as physical accuracy.

Until these gates pass, a paper should report negative/diagnostic results and an implementation
framework, not an improved world model.

## 8. Limitations

- The diagnostic results use one training seed and a reused development split. Null findings
  are evidence about the tested pipelines, not a universal impossibility result.
- The main experiments use Dominoes videos with 512x512 padded frames and a 1,024-token VQ
  representation. Copy collapse may be stronger in low-motion scenes and under token-level
  reconstruction losses; other representations or action-rich datasets could behave differently.
- The physical supervision audit finds unknown mechanism labels for >99% of frame pairs. We
  therefore cannot report mechanism accuracy for those samples, and we do not substitute weak
  RGB-change proxies for physical labels.
- The three-body framework has passed unit tests and smoke runs but has not been trained to
  convergence, has no trained PAM checkpoint, and has no multi-seed ablations.
- Some later shared experiment directories from October/November were not readable by the
  account used for this draft. Their results are excluded rather than reconstructed from memory.
- Compute was shared and strictly bounded; full 7B models and multi-seed sweeps remain future
  work.

## 9. Conclusion

In multi-step physical interaction scenes, a falling teacher-forced loss is not enough to
establish a latent-action world model. Our controls show copy collapse behind attractive
aggregate metrics, no clear motion gain from denser history or gated latent dynamics, and
overfitting of losses and formats without physical capability. We contribute a diagnostic
protocol that exposes these failures and a reproducible three-body schema with explicit
invariants for future work. The next contribution must be empirical: a trained, multi-seed,
held-out three-body system that clears the reward, ablation, and physical-metric gates above.

## References

- Yifu Qiu, Zheng Zhao, Waylon Li, Yftah Ziser, Anna Korhonen, Shay B. Cohen, and Edoardo M.
  Ponti. *Self-Improving World Modelling with Latent Actions.* arXiv:2602.06130, 2026.
- Sebastien Lachapelle. *On the Identifiability of Latent Action Policies.* arXiv:2510.01337,
  2025.
- Xiangteng Zhang. *On the Identifiability of Controlled World Models.* arXiv:2607.22430, 2026.
- Quentin Garrido, Tushar Nagarajan, Basile Terver, Nicolas Ballas, Yann LeCun, and Michael
  Rabbat. *Learning Latent Action World Models in the Wild.* PMLR v306, 2026.
- Jiaheng Chen, Tinghe Zhang, Yucheng Xiao, Xinyong Cai, Lan Yu, Juncheng Bu, Jiaxing Li, and
  Yunlong Wang. *ATM: Why Latent World Models Can Fail to Plan.* arXiv:2606.09028, 2026.
- Yifu Qiu, Yftah Ziser, Anna Korhonen, Shay B. Cohen, and Edoardo Maria Ponti. *Can VLMs
  Predict Future States? Bootstrapping World Models from Inverse Dynamics.* Findings of ACL
  2026, pp. 35579-35600, DOI 10.18653/v1/2026.findings-acl.1772.
- Ruchi Sandilya, Conor M. Liston, and Logan Grosenick. *Identifiable World Models from
  Pretrained Diffusion Representations.* arXiv:2610.07028, 2026.
- Chris Lu et al. *Towards end-to-end automation of AI research.* Nature, 2026.
- The Agentic Scientist. arXiv:2610.18933, 2026.
- PaperOrchestra. arXiv:2604.05018, 2026.
- Spark-to-Paper. arXiv:2608.11924, 2026.

## Appendix A. Reproducibility commands and artifacts

Planned commands (do not run against the final test split except for frozen final evaluation):

```bash
cd /villa/huangyt24-srt/swirl-with-pam
source /villa/huangyt24-srt/miniconda3/etc/profile.d/conda.sh
conda activate swirl
python -m pytest tests/ -q
python -m py_compile src/grpo/*.py src/grpo_idp/*.py scripts/*.py
bash -n scripts/train_trajectory.sh
python scripts/build_trajectory_data.py --help
python scripts/evaluate_trajectory.py --help
python scripts/rollout_trajectory.py --help
```

Real smoke used `Liquid_V1_7B`, two runs, eight windows, and the FDM teacher-forced mode:
2,048 generated image tokens and image-token accuracy 0.03857421875. The artifact paths and
limitations are in `docs/PAPER/EVIDENCE_LEDGER.md`; the paper's claims should be updated only
from scripts that write machine-readable JSON/CSV under a dated run directory.
