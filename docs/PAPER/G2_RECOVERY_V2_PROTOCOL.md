# Gate G2 recovery protocol v2 (frozen 2026-12-27 07:57:22 UTC)

Canonical JSON: `docs/PAPER/G2_RECOVERY_V2_PROTOCOL.json` (local mirror of
`/data/swirl-with-pam/repo/outputs/paper_pam/recovery_g2_v2/protocol/g2_recovery_v2_protocol.json`).
Local JSON sha256: `8c072b9631b89a68e1b480de33c673ffe832fbdb5814e04b125bb13b1e74485a`.

This protocol was frozen after diagnosing the v1 OOD `"no change"` control construct and
before any v2 fresh-subset model scores were computed. It preserves v1 as FAILED and does not
change v1 thresholds or subsets.

## Audit subset

- Source: official validation `trajectory_fdm/val/hf_dataset`, `split=val`.
- Excluded all transitions/runs in the old E11/E14 audits and the v1 recovery manifest
  (192 old transitions, 184 old runs), then excluded degenerate transitions and took one
  transition per run. Eligible: 2,375 transitions / 598 runs.
- Rank eligible runs by `sha256('20261227:run:run_id')`, take first 256; within each run choose
  the minimum-hash transition. Selected: 256 transitions / 256 unique runs with zero overlap
  with old/v1 subsets. Selected-ID list sha256:
  `727ad20eab16d5f93ba9fd3ea01fc073e90363e957e7904861c21029f744f6fa`.
- `noop_text` is the canonical schema-valid static action from the training distribution:
  `{"n_moved": 0, "max_disp": 0.0, "avg_speed": 0.0, "n_toppled": 0, "dir": [0.0, 0.0], "dir_label": "static", "summary": "Scene is static, no motion observed between the two frames."}`.
  `require_schema_valid_actions=true`; `perturbation_mode=nested`;
  `perturbation_replacement=noop` (the default static-JSON noop).

## Criterion (proportional majority gate)

- All three seeds must pass common checks: finite scores; zero schema-invalid actions; true
  mean greater than copy/noop/shuffled/length-matched; paired cluster-bootstrap 95% CI lower
  bound > 0 for true minus each control; true score std > `1e-8`; role separation.
- Nested checks per seed: `mean(perturb_1 - perturb_2) > 0`; `perturb_1 > perturb_2` strict
  win rate ≥ `0.50` on paired transitions; `true > perturb_1 > perturb_2` chain win rate
  ≥ `0.50` (ties count as non-wins).
- At least two of three seeds must pass nested checks (`min_passing_seeds=2`).

## Intervention

- Existing recovery checkpoints trained with the v1 OOD `"no change"` pair controls
  (`recovery_g2/contrastive_roles/sft_fdm_s{42,43,44}/final`) were audited unchanged; v2 did
  not retrain or tune on this fresh subset.

## Outcome — FAILED

Gate summary: `docs/PAPER/g2_recovery_v2_audit/gate_summary.json` (`passed=false`).
Common checks pass for all three seeds; only seed 44 passes nested checks (1/3 < 2 required).

| Seed | p1>p2 wins | p1>p2 win rate | tie rate | chain wins | chain win rate | mean p1-p2 | 95% paired CI | Nested |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 42 | 131/256 | 0.5117 | 0.2031 | 121/256 | 0.4727 | +0.003036 | [+0.002029, +0.004044] | FAIL (chain) |
| 43 | 73/256 | 0.2852 | 0.2500 | 56/256 | 0.2188 | -0.000523 | [-0.001637, +0.000618] | FAIL (all three) |
| 44 | 149/256 | 0.5820 | 0.1914 | 144/256 | 0.5625 | +0.004776 | [+0.003704, +0.005901] | **PASS** |

Per-seed audit mirrors: `docs/PAPER/g2_recovery_v2_audit/reward_audit_s{42,43,44}.json`.
**Gate G2 remains FAILED; no GRPO/three-body/test evaluation is authorized by v2.**
