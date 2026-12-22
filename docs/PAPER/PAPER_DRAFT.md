# PAM: Predictive Action Models as Physics-Consistent Latent Priors for Video World Models

*Readable Markdown mirror of `main.tex` (method-first manuscript).*

## Abstract

Video world models must predict multi-step physical evolution from observations, yet
action-labeled trajectories are scarce and latent action variables are underdetermined. We
introduce PAM, a *predictive action model* that supplies a history-conditioned prior over
latent action plans in a joint forward/inverse dynamics formulation. Given a context window,
an inverse dynamics model (IDM) infers a future plan, a forward dynamics model (FDM) renders
future observations conditioned on that plan, and PAM predicts the plan from history alone. We
derive a variational lower bound that couples all three roles, a posterior-reweighting
identity, a conditional mutual information lower bound for reciprocal updates, and a
group-relative policy optimization (GRPO) instantiation with frozen cross-role scorers and
explicit reward/reference separation. The derivation clarifies both what a learned prior
contributes---reweighting ambiguous plans by history regularities---and what it cannot
supply: physical information absent from the data likelihood or prior support. Because the
method is easy to validate with misleading proxies, we pair it with data-alignment,
reward-validity, copy-aware, and closed-loop evaluation gates, and summarize diagnostic
failures that motivate them. We provide a staged, resumable experiment pipeline with
machine-readable tracking and audit artifacts. Accessible physical annotations remain
unverified and no trained multi-seed three-body checkpoint is available, so this manuscript
specifies the method and falsification protocol without claiming a positive empirical gain.

## 1. Introduction

Latent-action world models such as SWIRL alternate between a forward world model and an
inverse dynamics model under GRPO. Extending this recipe to multi-step physical video raises
three problems: high-dimensional mostly-static observations allow copy collapse; future action
plans are underdetermined from history; and forward/inverse roles can co-adapt to weak
signals. Readable Dominoes diagnostics motivate these concerns: models agree with the last
input on 98--99% of VQ tokens and change only 0.125--0.438 tokens across horizons versus
137.56 in ground truth, while teacher-forced loss can fall as validation loss rises.

We make PAM a first-class latent-variable prior in a joint model over context, future
observation, and future action plan. Contributions:

1. a latent-plan probabilistic formulation with FDM, IDM, and PAM;
2. an ELBO, posterior identity, and conditional mutual information lower bound that link the
   three roles and yield frozen cross-role GRPO rewards;
3. physics-consistency and anti-gaming guardrails for data, rewards, and closed-loop metrics;
4. a reproducible local implementation with 207 passing tests and an explicit statement that
   positive empirical validation (H1--H4) is pending.

## 2. Related Work

- **World models and latent actions:** Ha & Schmidhuber (2018), Dreamer (Hafner et al., 2025),
  Genie (Bruce et al., 2024), V-JEPA 2 (Assran et al., 2025), SWIRL (Qiu et al., 2026).
- **Identifiability:** Lachapelle (2025), Zhang (2026), Sandilya et al. (2026).
- **Video/planning latent world models:** Garrido et al. (2026), Chen et al. (2026),
  Qiu et al. (2026, inverse dynamics bootstrap).
- **Reciprocity and failure modes:** Qiu et al. (2026, inverse dynamics bootstrap),
  Chen et al. (2026), Garrido et al. (2026).
- **Physical video data:** Dominoes and MOVi-A; physical labels are admitted only after
  alignment and provenance audits.

Across these lines, latent actions are not identified by predictive fit alone; teacher-forced
or token-level fit is not evidence of controllable rollout; inverse dynamics is useful but
fallible; and claims require closed-loop, copy-aware, trajectory-level evaluation. PAM makes
the prior over plans explicit and is complementary to identifiability assumptions.

## 3. Method

A transition is $T_i=(O_i,A_i,O_{i+1})$. A window with $C$ past and $N$ future transitions
defines context $H=(O_s,\dots,O_{s+C},A_s,\dots,A_{s+C-1})$, future observations
$Y=(O_{s+C+1},\dots,O_{s+C+N})$, and future plan $Z=(A_{s+C},\dots,A_{s+C+N-1})$. The three
models are:

- FDM: $p_\theta(Y\mid H,Z)$;
- IDM: $q_\phi(Z\mid H,Y)$;
- PAM: $p_\psi(Z\mid H)$.

The joint objective follows from the ELBO for $p_\psi(Z\mid H)p_\theta(Y\mid H,Z)$:

$$
\mathcal{L}_{\mathrm{ELBO}}(\theta,\phi,\psi)
= \mathbb{E}_{(H,Y)}\left[
-\mathbb{E}_{q_\phi(Z\mid H,Y)}[\log p_\theta(Y\mid H,Z)]
+\tau\,\mathrm{KL}\!\left(q_\phi(Z\mid H,Y)\|p_\psi(Z\mid H)\right)
\right].
$$

For fixed FDM and PAM, the KL-optimal posterior is

$$
q^\star(Z\mid H,Y)=\frac{p_\psi(Z\mid H)p_\theta(Y\mid H,Z)}
{\int p_\psi(Z'\mid H)p_\theta(Y\mid H,Z')\,dZ'}.
$$

PAM therefore reweights plans by their history compatibility, but cannot assign mass to a
plan with zero FDM likelihood or zero prior support. A conditional-MI lower bound gives the
reciprocal FDM reward:

$$
I(Y;Z\mid H)\ge H_{p_\psi}(Z\mid H)
+\mathbb{E}_{p_\psi(Z\mid H)p_\theta(Y\mid H,Z)}[\log q_\phi(Z\mid H,Y)],
\qquad
R_{\mathrm{FDM}}(\hat Y;H,Z)=\log q_{\bar\phi}(Z\mid H,\hat Y).
$$

The frozen-reward IDM signal is

$$
R_{\mathrm{IDM}}(Z;H,Y)=\log p_{\bar\theta}(Y\mid H,Z)
+\lambda_{\mathrm{prior}}\log p_{\bar\psi}(Z\mid H).
$$

PAM can be trained by posterior distillation,

$$
\mathcal{L}_{\mathrm{PAM}}^{\mathrm{distill}}(\psi)
=\mathbb{E}_{(H,Y)}\mathbb{E}_{Z\sim q_{\bar\phi}(Z\mid H,Y)}[-\log p_\psi(Z\mid H)],
$$

or, after reward audit, by reciprocal GRPO with
$R_{\mathrm{PAM}}(Z;H,Y)=\log p_{\bar\theta}(Y\mid H,Z)
+\lambda_{\mathrm{IDM}}\log q_{\bar\phi}(Z\mid H,Y)$.

For a group $o_i\sim\pi_{\omega_{\mathrm{old}}}$ with rewards $R_i$, GRPO uses normalized
advantages $\hat A_i=(R_i-\bar R)/(\mathrm{std}(R)+\varepsilon)$ and the clipped ratio
objective with a separately resolved KL reference checkpoint. Zero-variance groups are logged
as skipped updates rather than counted as learning. FDM, IDM, and PAM updates use distinct
policies, frozen scorers, and references.

## 4. Failure Modes and Guardrails

- **Physical alignment:** never admit a physical label until RGB/physics timestamps,
  identities, state, contact, and intervention provenance pass the alignment audit.
- **Leakage and splits:** continuous windows, shared `transition_id`/`run_id`/`split`, reject
  `id_test`/`ood_test` during training, and prevent future-label leakage.
- **Token accounting:** future-only visual labels, one `<eoi>` per frame, prompt/padding masks,
  VQ offset/embedding preservation (never shrink below visual vocabulary size).
- **Reward validity:** held-out monotonicity against copy/shuffled controls, nonzero group
  variance, separated policy/reward/reference checkpoints, explicit `allow_self_reward`, and
  reward-hacking probes.
- **Evaluation:** global/motion/background PSNR, SSIM, LPIPS; raw/VQ copy and GT
  reconstruction controls; source-agreement and horizon-token change audits; action exact
  match/token accuracy/validity; closed-loop PAM-to-FDM rollouts; trajectory-level paired
  bootstrap and at least three training seeds.

## 5. Experimental Protocol

Arms: FDM-only, IDM-only, two-body FDM+IDM, three-body without PAM reward, full three-body,
and copy/shuffled-plan controls. Hypotheses:

- **H1 (prior accuracy):** PAM ranks held-out true plans above copy/no-op and shuffled plans.
- **H2 (variance reduction):** PAM regularization improves IDM plan accuracy/likelihood without
  collapsing diversity.
- **H3 (closed-loop motion):** PAM-to-FDM improves motion LPIPS over matched plan controls
  with a trajectory-level 95% CI excluding zero and acceptable background degradation.
- **H4 (persistence/physical validity):** gains hold across at least three seeds and improve
  independently verified physical-state metrics rather than only token loss.

Stages: data/alignment audit -> supervised warm-start -> reward audit -> three-body GRPO ->
locked held-out closed-loop evaluation. A failure at any gate stops the later stage.

## 6. Empirical Status and Diagnostic Evidence

No positive PAM or three-body result is claimed in this version. Readable diagnostics show:

- 8-trajectory Dominoes overfit: train global CE 0.831 -> 0.0069, validation CE 1.153 ->
  1.929, validation motion LPIPS 0.51694 -> 0.51611;
- paired sparse/dense study: source-token agreement 98--99%, predicted horizon change
  0.125--0.438 vs ground-truth 137.56; DENSE$-$SPARSE motion LPIPS $-0.00099$
  (95% CI $[-0.00261,+0.00054]$);
- physics schema audit: 8,779 runs / 70,232 transitions, but 0 samples releasable for SFT;
  RGB/physics timing and several fields remain unverified, and >99% of earlier mechanism
  labels are `unknown`;
- software: 207 local tests pass; no trained PAM or three-body checkpoint is available.

See `EVIDENCE_LEDGER.md` for source mapping and scope caveats.

## 7. Limitations and Conclusion

A prior cannot create evidence; frozen weak models can be gamed; physical labels are not
adequate for state-level claims; accessible pilots are single-seed and reused-dev; unreadable
October/November artifacts are excluded; no trained three-body checkpoint exists. The
method's value is a precise prior-based objective and a falsifiable gate protocol. The next
contribution must be a multi-seed, held-out three-body evaluation that clears these gates.

## Key equations (see `main.tex` for full numbering)

1. Window convention: $T_i=(O_i,A_i,O_{i+1})$, context/past/future partition.
2. Role conditionals: FDM $p_\theta(Y\mid H,Z)$, IDM $q_\phi(Z\mid H,Y)$, PAM $p_\psi(Z\mid H)$.
3. ELBO and joint KL loss.
4. Bayes posterior reweighting identity.
5. Conditional mutual information lower bound and FDM/IDM/PAM rewards.
6. Clipped GRPO objective with separate reference.
