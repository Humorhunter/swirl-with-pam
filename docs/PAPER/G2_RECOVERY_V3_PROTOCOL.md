# Gate G2 recovery protocol v3 (frozen 2026-12-28 06:21:56 UTC)

Canonical JSON: `docs/PAPER/G2_RECOVERY_V3_PROTOCOL.json` (local mirror of
`/data/swirl-with-pam/repo/outputs/paper_pam/recovery_g2_v3/protocol/g2_recovery_v3_protocol.json`).
Raw local JSON sha256: `3f24c4e4a688d251918cb15f6fd065cd8d31ceaccbb25922b966e2c8232f2372`.
Canonical manifest sha256 recorded in the gate summary (sorted-key JSON digest):
`e5398434e4df64a9b8a06f2746b46324b2ac22419e35d157a4f3986b514da1ee`.
Intervention mirror: `docs/PAPER/G2_RECOVERY_V3_INTERVENTION.json` (sha256
`3418fe399c6b1a9e496eeaff274b614c3267b7f2faf0b9ad70b2ee898c59033a`).

This protocol was frozen after development-only diagnosis of the v2 near-miss and before any
v3 fresh-subset model scores were computed. It preserves v1 and v2 as FAILED and does not
change their subsets, criteria, or results.

## Audit subset

- Source: official validation `trajectory_fdm/val/hf_dataset`, `split=val`.
- Excluded all transitions/runs in the four old E11/E14 audits and both prior G2 manifests
  (v1 and v2): 448 old transitions, 440 old runs. Removed degenerate transitions and took
  one transition per run. Eligible: 1,356 transitions / 342 runs.
- Rank eligible runs by `sha256('20261228:run:run_id')`, take the first 256; within each run
  choose the minimum-hash transition. Selected: 256 transitions / 256 unique runs with zero
  overlap with all prior audit/protocol subsets. Selected-ID list sha256:
  `e54a256245a7a754199a60c94c0e39b590f8188d2e92c853881ae6ae8f0e64d7`.
- `noop_text` is the canonical schema-valid static action from training:
  `{"n_moved": 0, "max_disp": 0.0, "avg_speed": 0.0, "n_toppled": 0, "dir": [0.0, 0.0], "dir_label": "static", "summary": "Scene is static, no motion observed between the two frames."}`.
  `require_schema_valid_actions=true`; `perturbation_mode=nested`;
  `perturbation_replacement=noop`.

## Criterion (proportional majority gate)

- All three seeds must pass common checks: finite scores; zero schema-invalid actions; true
  mean greater than copy/noop/shuffled/length-matched; paired cluster-bootstrap 95% CI lower
  bound > 0 for true minus each control; true score std > `1e-8`; role separation.
- Nested checks per seed: `mean(perturb_1 - perturb_2) > 0`; `perturb_1 > perturb_2` strict
  win rate >= `0.50` on paired transitions; `true > perturb_1 > perturb_2` chain win rate
  >= `0.50` (ties count as non-wins).
- At least two of three seeds must pass nested checks (`min_passing_seeds=2`).

## Intervention

- Triplet dataset: `scripts/build_fdm_ordinal_triplets.py` built 24,960 ordered groups /
  74,880 rows (`true`, `perturb_1`, `perturb_2`) from the training split only (25,344 source
  samples; 378 ineligible dropped; 6 tail rows dropped; max length 6,782). `perturb_1`
  replaces the final future action with the canonical static JSON noop; `perturb_2`
  replaces the final two actions with it; all rows retain the original true future target.
  Static-noop sha256: `5cdda6656cf41cdbd6d87ad7a03fe707b19adfce92e200c3e41a3f3b7c5635ac`.
- Training initialized from the existing recovery checkpoints
  (`recovery_g2/contrastive_roles/sft_fdm_s{42,43,44}/final`), fixed budget 528 optimizer
  steps per seed, world size 8, micro-batch 1, gradient accumulation 3, lr `2e-5`, weight
  decay `0.01`, warmup ratio `0.03`, max grad norm 1.0, max length 8,192, AdamW.
- Row objectives (mean-token CE; stop-gradient in every hinge baseline):
  - true: `1.0 * CE_true`;
  - perturb_1: `0.5 * CE_p1 + 1.0 * ReLU(0.03 - (CE_p1 - sg(CE_true)))`;
  - perturb_2: `0.25 * CE_p2 + 1.0 * ReLU(0.03 - (CE_p2 - sg(CE_true))) +
    1.0 * ReLU(0.03 - (CE_p2 - sg(CE_p1)))`.
- Why the CE anchors: the unanchored one-sided triplet objective leaves perturbed-row CE
  unbounded once the hinge turns off. An unanchored development seed-43 checkpoint collapsed
  to validation static-plan CE > 1000 (reward clamped to -10) despite low training loss. The
  positive perturbed-row CE anchors bound that CE and prevent the drift.
- Development diagnostics only (previously used v2 256-transition subset, never final): all
  three anchored seeds passed every common check and achieved `perturb_1 > perturb_2` and
  `true > perturb_1 > perturb_2` wins on 256/256 transitions. No fresh v3 subset score was
  used to choose the intervention.

## Outcome — PASSED

Gate summary: `docs/PAPER/g2_recovery_v3_audit/gate_summary.json` (`passed=true`; created
`2026-12-28T06:48:58Z`). All three seeds pass every common and nested check; 3/3 seeds pass
nested checks (threshold 2).

| Seed | true mean (std) | copy | noop | shuffled | len-match | perturb_1 | perturb_2 | p1>p2 / chain | mean p1-p2 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | -0.654545 (0.198131) | -0.656078 | -0.714027 | -0.656467 | -0.656590 | -0.682026 | -0.714027 | 256/256; 256/256 | +0.032001 [+0.031399, +0.032593] |
| 43 | -0.652313 (0.196677) | -0.653233 | -0.711452 | -0.653484 | -0.653751 | -0.679974 | -0.711452 | 256/256; 256/256 | +0.031479 [+0.030891, +0.032040] |
| 44 | -0.654991 (0.198471) | -0.656216 | -0.715240 | -0.655807 | -0.656208 | -0.682636 | -0.715240 | 256/256; 256/256 | +0.032604 [+0.032032, +0.033149] |

All schema-validity, finiteness, variance, control-delta CI, perturbation-distinctness, and
role-separation checks pass in all three seeds (zero schema-invalid actions; all true-minus-
control paired 95% CIs exclude zero; e.g. true-copy deltas `+0.000919` to `+0.001534` with CI
lows `+0.000439` to `+0.000873`; true-noop `+0.0591` to `+0.0602`).

Per-seed audit mirrors: `docs/PAPER/g2_recovery_v3_audit/reward_audit_s{42,43,44}.json`.

**Gate G2 PASSES under the frozen v3 protocol.** v1 and v2 remain FAILED and unchanged. No
PAM GRPO, three-body, closed-loop, or locked-test evaluation is reported here; any follow-on
training still requires its own pre-registered protocol and execution.
