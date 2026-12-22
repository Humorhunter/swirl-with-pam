#!/usr/bin/env python
"""Final visual audit; preserve earlier build artifacts and flag alignment blocker."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from domino.data import write_json
from domino.physics_pipeline import Archives, load_state
from domino.physics_extract import prim_blocks, vector
from domino.physics_visualization import overlay,project_render_square

p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--data-root',required=True);a=p.parse_args()
out=Path(a.output_dir);root=Path(a.data_root)
dest=out/'review_120_audited.html'
if dest.exists():raise SystemExit('Refusing to overwrite audit')
cfg={k:v['value'] for k,v in json.loads((out/'thresholds_v1.json').read_text())['thresholds'].items()}
archives=Archives(root,out);archives.build()
manifest=json.loads((out/'review_manifest.json').read_text())
parts=['<!doctype html><meta charset="utf-8"><title>Domino Physics v1 — audited review</title>',
       '<style>body{font:15px system-ui;background:#151923;color:#eee;margin:24px}article{border:1px solid #555;margin:20px 0;padding:16px}img{max-width:49%}pre{white-space:pre-wrap}input{width:60%}.warning{background:#633;padding:18px}select,button{padding:8px}</style>',
       '<h1>Physics schema v1：120 样本核查</h1><div class="warning">人审未完成，训练门禁关闭。粉色 D### 和黄色 raw_ball 是物理数组中同索引帧的投影，并非已证实与 RGB 同时刻的检测框。原始 fy 与实际视频宽高比不一致；本报告按 USD 水平光圈和方形像素投影。球首帧存在位置偏差，禁止凭图拟合一个时间偏移并当作真值。以下事件是物理流内的候选监督；经过图像时间对齐确认前，所有样本的 first-SFT eligibility 均为 false。</div>',
       '<p>保留旧 review_120.html 作为构建记录；最终审阅以本页为准。raw COM 轨迹可能投影到被遮挡对象上，不表示实例分割真值。地面和无法确认的状态不伪造 overlay。</p><button onclick="download()">导出人审记录</button>']
for n,item in enumerate(manifest['samples']):
    record=json.loads((out/'runs'/f'{item["run_id"]}.json').read_text())
    row=next(s for s in record['samples'] if s['transition_id']==item['transition_id'])
    s,_,error=load_state(archives,row['run_id'],cfg)
    images=[overlay(root,row,s,f) for f in (row['frame_from'],row['frame_to'])]
    details={k:row[k] for k in ('event','external_intervention','baseline_action_text','structured_action_text')}
    details.update(candidate_contacts=row['measurements'].get('candidate_contacts',[]),
                   inferred_edges=row['measurements'].get('inferred_propagation_edges',[]),
                   raw_state_validation_error=error,allowed_as_fdm_condition=False,first_sft_eligible=False,
                   temporal_alignment='unverified; do not treat same numeric index as established RGB/state synchronization')
    title=f'{n+1}. {row["transition_id"]}: {row["frame_from"]} → {row["frame_to"]}, {row["split"]}, N={row["physical_context"].get("domino_count")}'
    parts.append(f'<article data-id="{html.escape(row["transition_id"])}"><h2>{html.escape(title)}</h2><img src="{images[0]}"><img src="{images[1]}"><pre>{html.escape(json.dumps(details,ensure_ascii=False,indent=2))}</pre><label>身份 <select class="mapping"><option>pending</option><option>pass</option><option>fail</option><option>uncertain</option></select></label> <label>时序 <select class="alignment"><option>pending</option><option>pass</option><option>fail</option><option>uncertain</option></select></label><input placeholder="审阅人、证据、事件或 ID 修正"></article>')
parts.append('<script>function download(){let reviews=[...document.querySelectorAll("article")].map(a=>({transition_id:a.dataset.id,mapping:a.querySelector(".mapping").value,alignment:a.querySelector(".alignment").value,reviewer_and_evidence:a.querySelector("input").value}));let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({reviews},null,2)],{type:"application/json"}));a.download="human_review.json";a.click()}</script>')
dest.write_text('\n'.join(parts))
run='dominoes_21b8d802_0';payload,_=archives.read(run);s,_,_=load_state(archives,run,cfg)
initial=vector(prim_blocks(payload['usda'].decode())['TriggerBall'],'xformOp:translate')
bi=next(m['array_index'] for m in s['mapping'] if m['object_type']=='ball')
delta=float(np.linalg.norm(s['world'][bi,0]-initial))
audit={'status':'unverified_alignment_blocks_all_first_sft','first_sft_eligible_samples':0,
       'high_confidence_state_labels_are_not_verified_image_pair_labels':True,
       'example_run':run,'usd_initial_trigger_ball_world_m':initial.tolist(),
       'raw_com_frame_zero_trigger_ball_world_m':s['world'][bi,0].tolist(),'position_difference_m':delta,
       'camera_fx_normalized':s['camera']['camera']['focal_length'][0][0],
       'camera_fy_normalized_recorded':s['camera']['camera']['focal_length'][0][1],
       'camera_fy_expected_square_pixels_1920x1080':s['camera']['camera']['focal_length'][0][0]*1920/1080,
       'projection_evidence':'scene USD focalLength=12, horizontalAperture=20.955; frames/README.md 1920x1080 -> padded square; initial USD landmark projections manually inspected by assistant, not human review.',
       'time_offset_applied':None,'required_evidence':['physics sample timestamps and render exposure timestamps','exporter transform/intrinsics convention','independent human review of overlays'],
       'final_review_html':dest.name,'review_samples':len(manifest['samples']),'human_review_completed':False,'gate_passed':False}
write_json(out/'alignment_audit.json',audit)
print(json.dumps(audit,indent=2))
