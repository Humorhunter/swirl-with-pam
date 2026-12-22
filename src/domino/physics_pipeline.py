"""CPU-only, resumable archive audit and dataset/report production."""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import html
import io
import json
import os
from pathlib import Path
import random
import tarfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from PIL import Image, ImageDraw
import numpy as np
from .data import read_jsonl, sha256, write_json
from .physics_contract import canonical, schema, validate, check_splits, fdm_condition, metrics
from .physics_extract import scene_state, extract, object_mapping, npz


def atomic_json(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.partial')
    write_json(tmp,value);os.replace(tmp,path)


class Archives:
    def __init__(self, root, out):
        self.root=Path(root);self.out=Path(out);self.index={};self.handles={}

    def build(self):
        for kind in ('scene','physics','cameras'):
            for path in sorted((self.root/kind/'dominoes').glob('*.tar')):
                relative=str(path.relative_to(self.root));stat=path.stat()
                cache=self.out/'index'/f'{path.stem}.json';cache.parent.mkdir(exist_ok=True,parents=True)
                signature=[stat.st_size,stat.st_mtime_ns]
                if cache.exists():
                    record=json.loads(cache.read_text())
                    if record['signature']!=signature:raise ValueError('Archive changed; use a new version directory')
                else:
                    members={}
                    with tarfile.open(path,'r:') as tar:
                        for m in tar:
                            name=m.name;run=name.split('/')[0]
                            key=None
                            if kind=='scene':
                                if name.endswith('.usda'):key='usda'
                                elif name.endswith('/dominoes.py'):key='source'
                                elif name.endswith('/metadata.json'):key='metadata'
                            elif kind=='cameras' and name.endswith('/ThreeQuarter.json'):key='camera'
                            elif kind=='physics' and '/ThreeQuarter_' in name:
                                suffix=name.rsplit('_',1)[1]
                                key={'com.npz':'com','rot.npz':'rot','velocity.npz':'velocity','static.json':'static'}.get(suffix)
                            if key and m.isfile():members.setdefault(run,{})[key]=[relative,m.offset_data,m.size,name]
                    record={'signature':signature,'members':members};atomic_json(cache,record)
                for run,values in record['members'].items():self.index.setdefault(run,{}).update(values)
                print('indexed',relative,'runs',len(record['members']),flush=True)

    def read(self,run):
        result={};hashes={}
        for key,(relative,offset,size,name) in self.index.get(run,{}).items():
            if relative not in self.handles:self.handles[relative]=open(self.root/relative,'rb')
            f=self.handles[relative];f.seek(offset);raw=f.read(size)
            if len(raw)!=size:raise ValueError('Truncated archive member')
            result[key]=raw;hashes[key]={'member':name,'archive':relative,'sha256':hashlib.sha256(raw).hexdigest()}
        return result,hashes


def load_state(archives,run,cfg):
    payload,hashes=archives.read(run)
    try:return scene_state(run,payload,cfg),hashes,None
    except (ValueError,KeyError,TypeError,IndexError) as exc:return None,hashes,str(exc)


def process_run(run, rows, payload, hashes, cfg, path):
    try:s=scene_state(run,payload,cfg);error=None
    except (ValueError,KeyError,TypeError,IndexError) as exc:s=None;error=str(exc)
    samples=[]
    for j,row in enumerate(rows):
        sample=extract(row,s,cfg,error)
        sample['input']['history_images']=[r['image_from'] for r in rows[max(0,j-2):j+1]]
        validate(sample);samples.append(sample)
    fallback_mapping=[]
    if s is None:
        try:fallback_mapping=object_mapping(run,npz(payload['com'])['segmentation_colors'],json.loads(payload['static']))
        except (KeyError,ValueError,TypeError):pass
    atomic_json(path,{'input_hashes':hashes,'mapping':s['mapping'] if s else fallback_mapping,
                      'validation':s['validation'] if s else {'error':error},'samples':samples})
    return run


def calibration(archives,groups,cfg,settings,out):
    runs=sorted(r for r,rows in groups.items() if rows[0]['split']=='train')
    rng=random.Random(settings['seed']);rng.shuffle(runs);runs=runs[:settings['calibration_runs']]
    values=defaultdict(list);failures={}
    for run in runs:
        s,_,error=load_state(archives,run,cfg)
        if error:failures[run]=error;continue
        values['speed_m_s'].extend(np.linalg.norm(s['velocity'],axis=-1).ravel().tolist())
        values['initial_domino_tilt_deg'].extend([float(s['tilt'][m['array_index'],0]) for m in s['mapping'] if m['object_type']=='domino'])
        values['initial_pose_position_error_m'].append(s['validation']['max_initial_domino_position_error_m'])
        for row in groups[run]:
            a,b=row['frame_from'],row['frame_to']
            values['interval_excursion_m'].extend(np.max(np.linalg.norm(s['world'][:,a:b+1]-s['world'][:,a:a+1],axis=-1),axis=1).tolist())
    result={'seed':settings['seed'],'train_runs':runs,'failures':failures,'quantiles':[0,0.1,0.25,0.5,0.75,0.9,0.99,1],
            'distributions':{k:{'n':len(v),'values':np.quantile(v,[0,.1,.25,.5,.75,.9,.99,1]).tolist()} for k,v in values.items()},
            'threshold_policy':'Fixed conservative operational thresholds; initial run-0 inspection plus fixed train-only distribution audit. No coverage optimization; rule confidence uncalibrated.'}
    atomic_json(out/'threshold_calibration.json',result)
    print('calibration complete',len(runs)-len(failures),'valid runs',flush=True)
    return result


def overlay(root,row,s,frame):
    image_path=root/(row['input']['baseline_images'][0] if frame==row['frame_from'] else row['input']['baseline_images'][1])
    with Image.open(image_path) as im:im=im.convert('RGB');im.thumbnail((640,480))
    draw=ImageDraw.Draw(im);width,height=im.size
    if s is not None:
        camera=s['camera']['camera'];focal=np.array(camera['focal_length']);center=np.array(camera['principal_point'])
        # Camera COM is USD/OpenGL: +Y up, -Z forward. Intrinsics use normalized image dimensions.
        for m in s['mapping']:
            if m['object_type'] not in ('domino','ball'):continue
            i=m['array_index'];pts=[]
            for f in range(row['frame_from'],frame+1):
                x,y,z=s['p'][i,f]
                if z>=0:continue
                uv=project_letterboxed([x,y,z],focal[f],center[f],width,height)
                pts.append(tuple(uv))
            if not pts:continue
            color='#ffff00' if m['object_type']=='ball' else '#ff55bb'
            if len(pts)>1:draw.line(pts,fill=color,width=2)
            x,y=pts[-1]
            if 0<=x<width and 0<=y<height:
                draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
                label='ball' if m['object_type']=='ball' else m['semantic_object_id'].replace('domino_','D')
                draw.text((x+3,y-7),label,fill=color,stroke_width=1,stroke_fill='black')
    else:draw.text((8,8),'Object overlays unavailable: invalid/missing physics',fill='yellow')
    buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=82)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()


def project_letterboxed(point, focal, center, width, height):
    # frames/README.md: 1920x1080 -> pad to 1920 square -> resize 512 square.
    # Normalized pinhole coordinates must first map into the original 16:9 content.
    x,y,z=point
    uv=np.array(center)+[focal[0]*x/-z,-focal[1]*y/-z]
    return np.array([uv[0]*width, ((1-1080/1920)/2+uv[1]*1080/1920)*height])


def make_review(selected,archives,cfg,root,out,settings):
    parts=['<!doctype html><meta charset="utf-8"><title>Domino Physics v1 review</title>',
           '<style>body{font:15px system-ui;background:#141820;color:#eee;margin:24px}article{padding:18px;border:1px solid #555;margin:20px 0}img{max-width:49%}pre{white-space:pre-wrap}input{width:65%}select,button{padding:8px}</style>',
           '<h1>Physics schema v1 — human review pending</h1><p>Seeded stratified random sample. Pink D### = semantic domino ID; yellow ball = trigger_ball. COM tracks projected from camera coordinates. Hidden objects may still have projected COM labels; overlay is not segmentation truth. Contacts and confidence are inferred, not calibrated ground truth. Initial velocity is an initial condition. Event/text FDM condition: FALSE.</p>',
           '<button onclick="download()">Export human review JSON</button>']
    manifest=[]
    for j,row in enumerate(selected):
        s,_,error=load_state(archives,row['run_id'],cfg)
        before,after=[overlay(root,row,s,f) for f in (row['frame_from'],row['frame_to'])]
        title=f'{j+1}. {row["transition_id"]} | {row["event"]["mechanism"]} | N={row["physical_context"].get("domino_count")} | {row["split"]}'
        details={k:row[k] for k in ('event','external_intervention','baseline_action_text','structured_action_text')}
        details['candidate_contacts']=row['measurements'].get('candidate_contacts',[])
        details['inferred_propagation_edges']=row['measurements'].get('inferred_propagation_edges',[])
        details['fdm_condition']=fdm_condition(row)
        parts.append(f'<article data-id="{html.escape(row["transition_id"])}"><h2>{html.escape(title)}</h2><p>Frames {row["frame_from"]} → {row["frame_to"]}</p><img src="{before}"><img src="{after}"><pre>{html.escape(json.dumps(details,indent=2))}</pre><label>Mapping review <select><option>pending</option><option>pass</option><option>fail</option><option>uncertain</option></select></label> <input placeholder="Reviewer and evidence / mapping or event correction"></article>')
        manifest.append({'transition_id':row['transition_id'],'run_id':row['run_id'],'mechanism':row['event']['mechanism'],
                         'domino_count':row['physical_context'].get('domino_count'),'review_status':'pending'})
    parts.append('<script>function download(){let rows=[...document.querySelectorAll("article")].map(a=>({transition_id:a.dataset.id,mapping_review:a.querySelector("select").value,reviewer_and_evidence:a.querySelector("input").value}));let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({schema_version:"1.0.0",reviews:rows},null,2)],{type:"application/json"}));a.download="human_review.json";a.click()}</script>')
    (out/'review_120.html').write_text('\n'.join(parts))
    atomic_json(out/'review_manifest.json',{'seed':settings['seed'],'count':len(manifest),'samples':manifest,'human_review_completed':False})
    return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--config',default='configs/domino_physics/thresholds_v1.json');p.add_argument('--limit-runs',type=int)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();root=Path(a.data_root);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=open(out/'.pipeline.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    settings=json.loads(Path(a.config).read_text());cfg={k:v['value'] for k,v in settings['thresholds'].items()}
    code_files=[Path(__file__),Path(__file__).with_name('physics_contract.py'),Path(__file__).with_name('physics_extract.py')]
    fingerprint={'config_sha256':sha256(a.config),'transitions_sha256':sha256(root/'transitions/count/transitions.jsonl'),
                 'code_sha256':{p.name:sha256(p) for p in code_files},'limit_runs':a.limit_runs}
    fp=out/'fingerprint.json'
    if fp.exists() and json.loads(fp.read_text())!=fingerprint:raise ValueError('Changed inputs/code/config: choose a new output directory')
    if (out/'COMPLETE.json').exists():
        print('Already complete; immutable output retained',flush=True);return
    atomic_json(fp,fingerprint);atomic_json(out/'schema.json',schema());atomic_json(out/'thresholds_v1.json',settings)
    status={'pid':os.getpid(),'session_id':os.getsid(0),'python':os.sys.executable,'device':'cpu','started_at':time.time(),'state':'indexing'}
    atomic_json(out/'status.json',status)
    archives=Archives(root,out);archives.build()
    rows=read_jsonl(root/'transitions/count/transitions.jsonl');splits=check_splits(rows);groups=defaultdict(list)
    for row in rows:groups[row['run_id']].append(row)
    for group in groups.values():group.sort(key=lambda r:r['frame_from'])
    runs=sorted(groups)
    if a.limit_runs:runs=runs[:a.limit_runs]
    atomic_json(out/'splits.json',splits)
    calibration(archives,groups,cfg,settings,out)
    shard=out/'runs';shard.mkdir(exist_ok=True)
    remaining=[]
    for run in runs:
        path=shard/f'{run}.json'
        if path.exists():
            record=json.loads(path.read_text());_,hashes=archives.read(run)
            if record['input_hashes']!=hashes:raise ValueError('Resume input hash mismatch')
            for sample in record['samples']:validate(sample)
        else:remaining.append(run)
    completed=len(runs)-len(remaining);pending=set();iterator=iter(remaining)
    # Bounded CPU workers. Archive handles are read only by the parent; workers receive bytes.
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        exhausted=False
        while pending or not exhausted:
            while not exhausted and len(pending)<2*a.workers:
                run=next(iterator,None)
                if run is None:exhausted=True;break
                payload,hashes=archives.read(run)
                pending.add(executor.submit(process_run,run,groups[run],payload,hashes,cfg,shard/f'{run}.json'))
            if not pending:break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:future.result();completed+=1
            if completed%25<len(done) or completed==len(runs):
                status.update(state='extracting',completed_runs=completed,total_runs=len(runs),workers=a.workers,updated_at=time.time())
                atomic_json(out/'status.json',status);print('processed',completed,'/',len(runs),flush=True)
    status['state']='aggregating';atomic_json(out/'status.json',status)
    counts=Counter();mechanisms=defaultdict(Counter);mapping_status=Counter();failures={};strata=defaultdict(list);rng=random.Random(settings['seed'])
    datasets=out/'datasets';datasets.mkdir(exist_ok=True)
    names=['train_high_confidence','val_high_confidence','test_id','test_ood','unlabeled_or_uncertain_pool']
    handles={(interface,name):open(datasets/f'{interface}_{name}.jsonl.partial','w') for interface in ('baseline','physics') for name in names}
    mapping_file=open(out/'object_mapping_manifest.jsonl.partial','w');all_refs=[];leak_checks=0;mapping_errors=0
    for run in runs:
        record=json.loads((shard/f'{run}.json').read_text())
        if 'error' in record['validation']:failures[run]=record['validation']['error']
        for m in record['mapping']:
            mapping_status[m['validation_status']]+=1;mapping_file.write(canonical(m)+'\n')
            mapping_errors+=m['semantic_object_id'] is None
        for sample in record['samples']:
            counts['transitions']+=1;counts['high_confidence']+=sample['high_confidence'];mechanisms[sample['split']][sample['event']['mechanism']]+=1
            fdm_condition(sample);leak_checks+=1
            part={'id_test':'test_id','ood_test':'test_ood'}.get(sample['split'])
            parts=[part] if part else ([sample['split']+'_high_confidence'] if sample['high_confidence'] else [])
            if not sample['high_confidence']:parts.append('unlabeled_or_uncertain_pool')
            for name in parts:
                counts[name]+=1
                # Dataset records reference the immutable audited sample, avoiding repeated large provenance payloads.
                index={'transition_id':sample['transition_id'],'run_id':run,'split':sample['split'],
                       'sample_file':f'../runs/{run}.json','sample_index':record['samples'].index(sample)}
                baseline={**index,'input_images':sample['input']['baseline_images'],'target_text':sample['baseline_action_text'],'protocol':'strict-SWIRL-pair-free-text'}
                physics={**index,'input':sample['input'],'target':{'event':sample['event'],'external_intervention':sample['external_intervention']},
                         'target_text':sample['structured_action_text'],'physical_context_source':index['sample_file'],'protocol':'physics-factorized-IDM-v1'}
                handles['baseline',name].write(canonical(baseline)+'\n');handles['physics',name].write(canonical(physics)+'\n')
            # Stratified reservoir sampling by event, step, domino-count band, and candidate mechanism.
            count=sample['physical_context'].get('domino_count',0)
            key=(sample['event']['mechanism'],sample['frame_from'],count//10,sample['measurements'].get('candidate_mechanism'))
            strata[key].append((rng.random(),run,sample['transition_id']))
            strata[key]=sorted(strata[key])[:2]
            all_refs.append({'run_id':run,'reference':{'event':sample['event']},'prediction':None})
    mapping_file.close();os.replace(out/'object_mapping_manifest.jsonl.partial',out/'object_mapping_manifest.jsonl')
    for f in handles.values():f.close();os.replace(f.name,str(f.name).removesuffix('.partial'))
    candidates=[x for key in sorted(strata,key=str) for x in strata[key]];rng.shuffle(candidates)
    selected=[];used_runs=set()
    # First guarantee observed mechanism coverage, then varied runs from shuffled strata.
    covered=set()
    for _,run,tid in candidates:
        record=json.loads((shard/f'{run}.json').read_text());sample=next(s for s in record['samples'] if s['transition_id']==tid)
        mech=sample['event']['mechanism']
        if mech not in covered:selected.append(sample);used_runs.add(run);covered.add(mech)
    for _,run,tid in candidates:
        if len(selected)>=settings['review_samples']:break
        if run in used_runs:continue
        record=json.loads((shard/f'{run}.json').read_text());selected.append(next(s for s in record['samples'] if s['transition_id']==tid));used_runs.add(run)
    review=make_review(selected,archives,cfg,root,out,settings)
    metric_report=metrics(all_refs);atomic_json(out/'metrics.json',metric_report)
    leakage={'protocol':'history-only','samples_checked':leak_checks,'passed':True,'allowed_fields':['physical_context.domino_count'],
             'target_derived_fields_allowed':False,'posterior_protocol_name':'posterior-conditioned',
             'note':'All event labels, transition texts, measurements, and privileged simulation fields excluded from autonomous FDM conditions.'}
    atomic_json(out/'leakage_audit.json',leakage)
    supported=[k for k,v in mechanisms['train'].items() if k!='uncertain' and v>=cfg['minimum_class_support']]
    summary={'counts':dict(counts),'runs':len(runs),'mechanisms_by_split':{k:dict(v) for k,v in mechanisms.items()},
             'mapping_status':dict(mapping_status),'unmapped_objects':mapping_errors,'failed_runs':failures,
             'review_samples':len(review),'schema_validation_samples':counts['transitions'],'gate_passed':False,
             'gate':{'automatic_mapping_passed':mapping_errors==0 and not failures,'supported_train_classes':supported,
                     'human_mapping_review_confirmed':False,'human_100_sample_review_passed':False,
                     'physical_metric_denominators_available':False,'leakage_passed':True,'reproducibility_rerun_pending':True},
             'training_started':False}
    atomic_json(out/'summary.json',summary)
    (out/'REPORT.md').write_text('# Domino Physics-Factorized IDM schema v1\n\n'
       '## 已完成\n\nCPU 归档审计、颜色对象连接、坐标/四元数检查、版本化阈值、两套数据索引、整轨迹划分、可视化和泄漏审计。\n\n'
       f'处理 {len(runs)} 个 trajectory、{counts["transitions"]} 个 transition；高置信运动状态 {counts["high_confidence"]}。详情见 summary.json。\n\n'
       '## 已验证\n\n对象身份由 static.json 的 prim_path/color 与 NPZ segmentation_colors 连接。地面使用唯一静态几何匹配，单独标注 inferred。'
       '相机空间 COM 经 USD 行向量变换转世界坐标，wxyz 四元数经初始骨牌 USD 姿态核验。初始球速度来自 USD 和场景初始化代码，不能代替 frame 0 的已演化速度。'
       '每条标签通过 JSON schema 与字段 availability 检查；原生 run split 保留。\n\n'
       '## 仍不确定\n\n候选接触使用 sphere/OBB 与保守 OBB 面轴几何检查；不是真实接触或因果监督。'
       '骨牌传播前沿是当前区间增加倾角的对象集合，时序边是推断。分数是规则可靠性标记，尚未校准。'
       'free_motion 表示未观察到与骨牌的候选接触，不排除球与地面的接触。baseline 文本依据测量的可见状态变化模板，遮挡可辨性仍需人审。\n\n'
       '## 数据缺口与最小补采集\n\n需要逐物理子步时间戳、接触 prim ID 对/接触点/法线/冲量、外力/外冲量/释放的执行对象与向量/持续时间（包括明确空日志）、'
       '渲染帧到物理时刻对应、导出器坐标与四元数文档、包含地面的 segmentation ID 表。density=FAILED 不作为数字。'
       '人审应独立检查至少 100 个样本的身份和事件，为 val/test 建立字段级可信真值。\n\n'
       '## 门禁\n\n**未通过，不启动或建议启动 continued-SFT。** HTML 人审仍待完成，物理评测尚无独立真值/预测有效分母。'
       '格式有效性仅是数据契约检查，不能视为模型学会物理。下一阶段配置仅作为门禁通过后的待用草案。\n\n'
       '## 产物与恢复\n\n完整样本保存在 runs/；datasets/ 为两套带 target 的 JSONL 索引，sample_file/sample_index 指向完整上下文与逐字段 provenance。'
       'uncertain_pool 与 test 可能重叠，保留原 split，严禁把测试池用于训练。固定输入/代码哈希与 tar 成员哈希可审计。'
       'launcher 使用独立 tmux 会话和 CPU，日志与 status.json 持久保存。已完成目录不可重写，未完成目录按 run 原子恢复。\n')
    status.update(state='complete',completed_at=time.time());atomic_json(out/'status.json',status)
    atomic_json(out/'COMPLETE.json',{'fingerprint':fingerprint,'completed_at':time.time()})
    print(canonical(summary),flush=True)


if __name__=='__main__':
    main()
