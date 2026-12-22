# Dominoes Stage 1 配对结果

更新时间：2026-09-15T17:36:56.686027+00:00。训练与固定 dev 评估均完成。

训练完成的是 64-run overfit、128 optimizer steps（每组 1,048,576 target tokens）；pilot/final 未训练。单训练 seed=42；四个生成 seed 不代表多训练 seed。

## 配对审计

公共模型和初始 LoRA 哈希、train/val manifest、LoRA、学习率、训练 steps、seed、生成协议均一致，审计通过。B1 使用 val 选定 step 128；M1 使用 val 选定 step 96。两者最终保存步数均为 128，选中步数不同来自同一个预注册规则，未依据 dev 更换 checkpoint。

审计与权重 SHA256：`/villa/wanghao26/swirl-with-pam/eval/domino_action_free_stage1/dev_collection_20260915/pairing_audit.json`。固定 dev manifest SHA256：`b2122d062375831c5dc4b3f48aece227f27505b60c82f78e33ec02b15e9c15e9`。

## 固定 dev：128 trajectories（ID/OOD 各 64），每方法 640 次生成

| 指标 | B0 | B1 | M1 | Source copy | M1−B1 [95% CI] |
|---|---:|---:|---:|---:|---|
| global_psnr | 18.20029 | 20.75506 | 19.57445 | 28.31375 | -1.18061 [-1.47437, -0.90365] (n=128) |
| global_ssim | 0.42456 | 0.50385 | 0.47210 | 0.94550 | -0.03175 [-0.03966, -0.02439] (n=128) |
| global_lpips | 0.30778 | 0.18172 | 0.23137 | 0.04540 | +0.04965 [+0.03722, +0.06390] (n=128) |
| motion_psnr | 11.80317 | 11.73702 | 11.63918 | 12.12071 | -0.09784 [-0.25017, +0.04765] (n=124) |
| motion_ssim | 0.17456 | 0.19545 | 0.18196 | 0.25577 | -0.01349 [-0.02407, -0.00441] (n=124) |
| motion_lpips | 0.41195 | 0.33866 | 0.37455 | 0.27920 | +0.03589 [+0.02356, +0.04939] (n=124) |
| background_lpips | 0.30202 | 0.17260 | 0.22340 | 0.03298 | +0.05080 [+0.03800, +0.06538] (n=128) |
| source_copy_rate | 0.00000 | 0.00000 | 0.00000 | 1.00000 | +0.00000 [+0.00000, +0.00000] (n=128) |
| valid_image_rate | 1.00000 | 1.00000 | 1.00000 | 1.00000 | +0.00000 [+0.00000, +0.00000] (n=128) |
| blank_corrupt_rate | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 [+0.00000, +0.00000] (n=128) |
| target_token_nll | 1.39433 | 1.14206 | 1.16655 | N/A | +0.02449 [+0.02327, +0.02572] (n=128) |

PSNR 越高越好，SSIM 越高越好，LPIPS 越低越好。所有主表先在每个 trajectory 内平均四个固定 seed，再做 2,000 次 trajectory paired bootstrap。greedy 另存；不选最好 seed。空运动 mask 的区域指标为 N/A，不当成坏图；有效率/坏图率保留全部样本。

Source-copy 使用未经过 VQ 重建的原始 source，包含编码重建优势；copy rate 的 MAE<0.01 阈值不能排除“重建后的 source copying”。valid/blank 是解码和像素代理，不是球、骨牌或物理动态正确性。全零错误率的 bootstrap CI 退化，不能证明未来零失败。

## 门禁与失败案例

{
  "statistical_checks": {
    "motion_lpips_improved": false,
    "motion_ssim_improved": false,
    "valid_image_rate_noninferior": true,
    "blank_corrupt_rate_noninferior": true,
    "background_lpips_noninferior": false,
    "source_copy_rate_noninferior": true
  },
  "statistical_gate_passed": false,
  "scene_integrity_review": "pending",
  "overall_gate_passed": false,
  "status": "NOT_PASSED",
  "pilot_authorized": false,
  "new_training_started": false
}

- `dominoes_21b8d802_5816`：四-seed 平均 motion LPIPS Δ=0.37456801533699036，background LPIPS Δ=0.27818310260772705。这是指标退化案例，物体级原因需图像审阅。
- `dominoes_21b8d802_101`：四-seed 平均 motion LPIPS Δ=0.3186529651284218，background LPIPS Δ=0.3208831809461117。这是指标退化案例，物体级原因需图像审阅。
- `dominoes_21b8d802_8707`：四-seed 平均 motion LPIPS Δ=0.30897239968180656，background LPIPS Δ=0.35406843200325966。这是指标退化案例，物体级原因需图像审阅。

下一步：先完成固定 dev 和盲审，检查球/骨牌保留、运动方向及场景伪影；未通过不进入 pilot。不得据本轮 dev 做新的超参数选择。没有启动 GRPO、多场景、新训练或 sweep。

已审阅的验证失败图记录：`/villa/wanghao26/swirl-with-pam/eval/domino_action_free_stage1/dev_collection_20260915/validation_visual_review.json`。3733 seed43 出现构图/背景及骨牌排列漂移；6405 seed44 球移到下沿且背景改变。属于验证失败案例，不是 dev 失败率。

结果目录：`/villa/wanghao26/swirl-with-pam/eval/domino_action_free_stage1/dev_collection_20260915`。完整日志不读取；本次训练日志仅 tail -n 200（每个实际不足 200 行）。
