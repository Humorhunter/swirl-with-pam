# G5-v1 Experiment Outputs

Lightweight, text-and-image-only mirror of the remote G5 pipeline output.
Model checkpoints, datasets, and raw artifacts stay on the training machine and are not stored here.

## Latest snapshot

- Snapshot time (UTC): `Fri Jan  1 05:44:56 AM UTC 2027`
- Protocol: `g5_three_body_v1`, revision `1`
- Current stage: `sft_fdm_s42` — 786 / 3168 steps (25%), ETA about 51 minutes
- SFT completed: 0 / 9
- GRPO completed: 0 / 9
- Validation eval stages completed: 0 / 21
- FDM images available: 0 / 96 (generated later during FDM evaluation)

## What runs when

1. **Fresh SFT** (9 sequential jobs, 8 GPUs each):
   seeds 42/43/44 × roles FDM/IDM/PAM.
2. **GRPO** (9 arm-seed jobs: full / no_pam_reward / two_body × 3 seeds):
   scheduled on 8 GPUs as jobs finish.
3. **Validation evaluation** (21 stages, automatically after each GRPO arm-seed finishes):
   full: 4 per seed (`plan_ranking`, `action_eval`, `fdm_rollout` with PAM plan, `fdm_rollout` with copy control);
   no_pam_reward: 2 per seed (`action_eval`, `fdm_rollout` with PAM plan);
   two_body: 1 per seed (`fdm_rollout` with copy control).
4. **Validation gate**: runs after all 21 eval stages are merged.

## FDM evaluation and images

- FDM evaluation waits for the corresponding **GRPO arm-seed** final checkpoints; it does not run on the role-SFT models.
- Role-SFT stages currently have training logs and SwanLab metrics only; no SFT evaluation or generated images are scheduled.
- FDM stages save one comparison PNG per shard (8 per stage, 12 FDM stages, up to 96 PNGs).
- Each PNG shows source frame + predicted future frames row + ground-truth target frames row.
- Planned mirrored path for future images: `images/fdm/<stage>/shard<0-7>/*.png`.
- `copy` and `pam` are separate stages; a side-by-side copy-vs-PAM montage can be built later by pairing transition IDs if needed.

## Files

- `pipeline_status.json`: current pipeline/job status snapshot from the remote supervisor.
- `sft_fdm_s42.log.tail.txt`: latest progress/terminal tail for the active SFT job.
- `images/`: future FDM qualitative comparison PNGs (currently empty).

Remote source paths:
- Status: `/data/swirl-with-pam/repo/outputs/paper_pam/g5_v1/pipeline_status.json`
- Images: `/data/swirl-with-pam/repo/outputs/paper_pam/g5_v1/<arm>/sample_images/<stage>/shard<0-7>/`
