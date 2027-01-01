# G5-v1 Experiment Outputs

Lightweight, text-and-image-only mirror of the remote G5 pipeline output.
Model checkpoints, datasets, and raw artifacts stay on the training machine and are not stored here.

## Latest snapshot

- Snapshot time (UTC): `Fri Jan  1 01:58:22 PM UTC 2027`
- Protocol: `g5_three_body_v1`, revision `1`
- SFT: **9 / 9 complete** (fresh role checkpoints verified; cached handoff reused without retraining)
- GRPO: **8 running + 1 queued** (`full@44` waiting for a GPU)
  - Running: `two_body@42/43/44`, `no_pam_reward@42/43/44`, `full@42/43`
- Validation eval stages: 0 / 21 complete
- FDM images: 0 / 96 (generated later during FDM evaluation)

## What happens next

1. GRPO runs 9 arm-seed jobs (3 arms × 3 seeds, 450 optimizer steps each).
2. As each arm-seed finishes, its validation evaluation stages launch automatically on free GPUs.
3. After all 21 validation stages merge, the validation gate runs.
4. Locked `id_test` / `ood_test` evaluation remains blocked until a final freeze manifest is written.

## FDM evaluation and images

- FDM evaluation waits for the corresponding GRPO arm-seed final checkpoints.
- Role-SFT models have training logs and SwanLab metrics only; no SFT evaluation or generated images.
- FDM stages save one comparison PNG per shard (8 per stage, 12 FDM stages, up to 96 PNGs).
- Each PNG shows source frame + predicted future frames row + ground-truth target frames row.
- Planned mirrored path: `images/fdm/<stage>/shard<0-7>/*.png`.
- `copy` and `pam` are separate stages; a side-by-side copy-vs-PAM montage can be built later by pairing transition IDs.

## Files

- `pipeline_status.json`: current pipeline/job status snapshot from the remote supervisor.
- `images/`: future FDM qualitative comparison PNGs (currently empty).

Remote source paths:
- Status: `/data/swirl-with-pam/repo/outputs/paper_pam/g5_v1/pipeline_status.json`
- Images: `/data/swirl-with-pam/repo/outputs/paper_pam/g5_v1/<arm>/sample_images/<stage>/shard<0-7>/`
