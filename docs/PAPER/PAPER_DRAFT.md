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
method is easy to verify with misleading proxies, we pair it with data-alignment,
reward-validity, copy-aware, and closed-loop evaluation gates. We implement the staged
pipeline and train nine locked role-specific checkpoints across three seeds. On the official
validation split, supervised PAM plan-ranking diagnostics prefer true plans over copy,
shuffled, length-matched, and perturbed controls in every seed; however, frozen FDM reward
audits fail the pre-registered Gate G2 criteria for the base and all supervised FDM
checkpoints. After diagnosing the v1/v2 failures, a frozen v3 protocol using schema-valid
static JSON controls and a CE-anchored ordinal triplet FDM objective passes every common
and nested check in all three seeds (256/256 nested-order wins per seed), so Gate G2 passes
under v3. The frozen G4 protocol then launched the three-body GRPO arms across three seeds;
at the 2026-12-30T02:15Z status snapshot, all nine arm-seed jobs have completed training
and the validation-only evaluation queue has started, but no validation result exists yet.
Accessible physical annotations
remain unverified, and we claim no positive PAM-to-FDM or three-body empirical gain.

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
4. a reproducible local implementation (241 passing tests), nine executed role-SFT
   checkpoints across three seeds, completed PAM plan-ranking diagnostics, and a frozen G2
   recovery audit whose v3 schema-valid, CE-anchored ordinal triplet intervention passes all
   checks in all three seeds; a frozen G4 three-body GRPO protocol then launched nine
   arm-seed jobs (all nine training-complete at the 02:15Z snapshot, validation queue
   running, none evaluated), so positive empirical validation (H2--H4) remains pending.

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
locked held-out closed-loop evaluation. A failure at any gate stops the later stage. The
primary stage is `(C,N)=(3,2)`; sensitivity grids `(1,2)`, `(2,2)`, and `(3,3)` are
tokenized and audited, but no grid model experiment has been run.

## 6. Empirical Status and Diagnostic Evidence

No positive three-body or PAM-to-FDM gain is claimed. Completed evidence now includes:

- **Early diagnostics:** an 8-trajectory Dominoes overfit run lowered train global CE from
  0.831 to 0.0069 while validation CE rose from 1.153 to 1.929 and validation motion LPIPS
  stayed near 0.51694--0.51611. In the paired sparse/dense study, source-token agreement was
  98--99% and horizon token change was 0.125--0.438 vs. 137.56 in ground truth; DENSE$-$SPARSE
  motion LPIPS was $-0.00099$ (95% CI $[-0.00261,+0.00054]$). Physical supervision is not
  ready: the schema audit covers 8,779 runs / 70,232 transitions but 0 samples pass all SFT
  gates, and >99% of earlier mechanism labels are `unknown`.
- **Role-SFT stage (E13):** nine checkpoints (FDM/IDM/PAM x seeds 42--44) completed on the
  frozen training split. Validation CE is 0.6123/0.6114/0.6115 (FDM), 0.1001/0.1004/0.1000
  (IDM), and 0.0671/0.0665/0.0666 (PAM). These are supervised diagnostics; no test split was
  consulted.
- **Supervised PAM plan ranking (E15):** on all 3,168 validation transitions, true-plan NLL
  (0.0664--0.0671) is lower than copy (0.1456--0.1576), shuffled (0.1910--0.1985),
  length-matched (0.1912--0.1988), and perturbed (0.5930--0.8851 and 0.7234--0.8421) plans in
  all seeds; ranking accuracy is 0.9433--0.9459 and true-is-best 0.7891--0.7967. Paired
  run-cluster bootstrap intervals (2,000 resamples, 792 run clusters) for all four improvement
  contrasts exclude zero. Perturbation severity ordering is inconsistent across seeds, and
  this is teacher-forced ranking only—not closed-loop, GRPO, or Gate G2 evidence.
- **Reward gate failure (E11/E14):** frozen FDM reward audits on the same locked validation
  subset return `passed=false` for the base and all three supervised FDM checkpoints.
  True-minus-copy deltas are only $+0.000244/-0.000015/+0.000168$ for seeds 42/43/44, and
  shuffled/length-matched and perturbation-monotonicity checks fail. Thus initial SFT did
  not make the FDM a valid action-conditioned reward.
- **Frozen G2 recovery audit (E20/E21):** a disjoint 128-transition/120-run validation subset
  and one fixed-budget action-contrastive intervention (792 steps, 3 seeds) were frozen
  before scoring. Seeds 42 and 43 pass every nested check with paired 95% CIs excluding
  zero (true-minus-copy $+0.0126/+0.0108$; true-minus-noop $+0.1041/+0.0931$). Seed 44 passes
  all control and true-vs-perturbation checks (true-minus-copy $+0.0059$) but fails strict
  nested ordering: perturb-1 mean $-0.765091$ versus perturb-2 $-0.764870$ (gap $-0.000221$;
  post-hoc paired 95% CI $[-0.00576,+0.00543]$, so the two levels are statistically
  indistinguishable in this seed rather than reliably reversed). Because all three seeds had
  to pass independently, **Gate G2 remains failed** and no GRPO arm is run; the secondary
  legacy report also fails seed 44.
- **G2 v2 control-corrected audit (E22):** diagnosing E21 showed the literal `"no change"`
  control appears zero times in 126,720 training actions, while canonical schema-valid static
  JSON occurs 1,109 times. A fresh pre-registered v2 protocol used schema-valid static JSON
  controls and a proportional majority criterion on 256 new one-per-run validation
  transitions (256 runs; disjoint from E14 and v1); existing recovery checkpoints were
  audited without retraining. Common checks and schema validity passed in all seeds, but
  only seed 44 passed nested checks (p1$>$p2 win rate 0.582, chain 0.563); seed 42 failed
  only the chain win rate (0.473), and seed 43 failed nested mean/win/chain (0.285; chain
  0.219). With 1/3 passing seeds versus 2 required, **Gate G2 remains failed** and no GRPO
  run is authorized.
- **G2 v3 anchored-triplet recovery audit (E23):** a new training-only triplet builder made
  schema-valid nested static-JSON perturbations (`true`, `perturb_1`, `perturb_2`) from
  24,960 eligible training windows (74,880 rows). An unanchored development seed-43 run
  exposed a one-sided-hinge failure: validation static-plan CE exceeded 1,000 and reward
  clamped to `-10` despite low training CE. Adding positive CE anchors on perturbed rows
  (`0.5` on `perturb_1`, `0.25` on `perturb_2`) prevented the drift; after development-only
  checks on the already-used v2 subset, a fresh pre-registered v3 protocol on 256 new
  one-per-run validation transitions (256 runs; disjoint from old audits, v1, and v2) was
  frozen and audited for seeds 42/43/44. All three seeds pass every common and nested check with
  nested-order wins 256/256 and chain wins 256/256 in each seed; mean `perturb_1 - perturb_2`
  gaps are `+0.032001/+0.031479/+0.032604` (paired 95% CI lows `+0.031399/+0.030891/+0.032032`).
  True-minus-copy deltas are `+0.001534/+0.000919/+0.001225` with all 95% CI lower bounds
  above zero. **Gate G2 passes under v3**; v1 and v2 remain failed and unchanged.
- **Three-body GRPO training complete; validation running (E24/E27):** after G2 passed, the
  frozen G4 revision-2 protocol (`2026-12-28T08:22:11Z`) fixed nine jobs: three arms
  (`two_body`, `no_pam_reward`, `full`) times seeds 42--44, 450 optimizer steps each, with
  validation-only selection and locked test splits. Training launched at `08:22:35Z` with
  eight concurrent GPUs; the ninth job (`full`, seed 44) started at `02:43:02Z` on the next
  freed GPU. By `2026-12-30T02:15:10Z` all nine jobs had completed 450/450 steps with
  return code 0 (4,050/4,050 optimizer steps), with no reported error or OOM event. The
  validation-only queue verified all final checkpoints at `02:15:30Z` and started its first
  of 39 stages (`eval_pam_full_s42`, plan ranking); at the `02:15:43Z` snapshot one stage
  was running, 38 were pending, and the 21-input gate was pending. No validation result
  exists yet. Earlier phase-level telemetry (E24) was noisy and included occasional
  zero-variance reward groups (phase-average fraction up to 0.187); it is not a validation
  or hypothesis-test result, and no mid-run protocol change was made.
- **Partial IDM role evaluation (E17):** seed 42 has 12,672 records (3,168 x 4 generation
  seeds), teacher NLL 0.100091, teacher token accuracy 0.9606, and 100% valid formats. The
  free-running generation was capped at 128 tokens while mean target length is 227.68 tokens,
  so its zero exact match and normalized edit distance (0.5097) are truncation-confounded.
  Seeds 43/44 later merged with the same 12,672-record protocol and cap-128 caveat (teacher
  NLL 0.100435/0.100007, format validity 1.0); the queued corrected 256-token diagnostic
  was cancelled, so no untruncated free-run plan-recovery result exists.
- **Data and software readiness (E16/E18/E25/E27):** primary and three sensitivity-grid data
  stages pass schema/split/VQ audits with zero invalid samples or split overlaps; the local
  suite passes 241 tests. Final checkpoints from all nine G4 arm-seed jobs exist and
  validation-only evaluation is running, but no validation result or gate report exists, and
  no grid SFT, closed-loop rollout, or locked-test evaluation has run.

See `EVIDENCE_LEDGER.md` for source mapping and scope caveats.

## 7. Limitations and Conclusion

A prior cannot create evidence; frozen weak models can be gamed, and the failed FDM reward
audit demonstrates this risk empirically. Physical labels remain inadequate for state-level
claims. Role-SFT diagnostics are not three-body or closed-loop results, and the IDM
free-running evidence is affected by a generation-length cap. The accessible older pilots
use a single seed and reused development data, and unreadable October/November artifacts are
excluded. The method's value is a precise prior-based objective plus a falsifiable staged
protocol. The initial and v1/v2 FDM reward audits failed Gate G2, but a v3 schema-valid,
CE-anchored ordinal triplet intervention was frozen on a fresh 256-transition/256-run
validation subset after development diagnosis, and all three seeds pass both common and
nested checks (including 256/256 nested-order wins per seed). Gate G2 therefore passes under
v3, while v1 and v2 remain failed. The frozen G4 protocol has now launched the three-body
GRPO arms; all nine arm-seed jobs had completed all 450 steps and validation-only
evaluation had started, but no validation result existed yet, so training completion is not
a result. The paper remains a method-and-diagnostic contribution with a validated
reward-gate result, training-status evidence, and no evaluated G4 or three-body empirical
claim.

## Key equations (see `main.tex` for full numbering)

1. Window convention: $T_i=(O_i,A_i,O_{i+1})$, context/past/future partition.
2. Role conditionals: FDM $p_\theta(Y\mid H,Z)$, IDM $q_\phi(Z\mid H,Y)$, PAM $p_\psi(Z\mid H)$.
3. ELBO and joint KL loss.
4. Bayes posterior reweighting identity.
5. Conditional mutual information lower bound and FDM/IDM/PAM rewards.
6. Clipped GRPO objective with separate reference.
