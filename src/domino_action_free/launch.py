"""One-shot GPU selection and launch. No sleep or GPU polling scheduler."""
import argparse
import datetime
import json
import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import time
from domino.data import write_json


def snapshot(allow_shared=False,memory_budget_mib=27648,reserve_mib=4096):
    if memory_budget_mib<=0 or reserve_mib<0:raise ValueError('Invalid GPU memory budget/reserve')
    cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    processes=[]
    for line in apps.splitlines():
        if line.strip():
            uuid,pid,memory=[x.strip() for x in line.split(',')];processes.append({'uuid':uuid,'pid':int(pid),'memory_mib':memory})
    gpu=[]
    for line in cards.splitlines():
        i,uuid,total,used,free,util=[x.strip() for x in line.split(',')]
        enough=int(free)>=memory_budget_mib+reserve_mib
        idle=int(used)<1024 and int(util)<5 and not any(p['uuid']==uuid for p in processes)
        gpu.append({'index':int(i),'uuid':uuid,'total_mib':int(total),'used_mib':int(used),'utilization':int(util),
                    'free_mib':int(free),'available':enough and (allow_shared or idle)})
    return {'gpus':gpu,'processes':processes,'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'policy':{'allow_shared_gpu':allow_shared,'per_process_pytorch_budget_mib':memory_budget_mib,'reserve_mib':reserve_mib,
                      'required_free_mib':memory_budget_mib+reserve_mib}}


def worker(a):
    log=Path(a.log);log.parent.mkdir(parents=True,exist_ok=True)
    with open(log,'a',buffering=1) as stream:
        os.dup2(stream.fileno(),1);os.dup2(stream.fileno(),2)
        if a.wait_fifo:
            # A single blocking dependency read, not a polling loop. M1 has its own session.
            with open(a.wait_fifo) as f:outcome=json.loads(f.readline())
            if outcome['exit_code']!=0:
                print('Dependency B1 failed; M1 not started.',flush=True);return
        state=snapshot(a.allow_shared,a.memory_budget_mib,a.reserve_mib)
        if not any(g['index']==a.gpu and g['available'] for g in state['gpus']):
            print('GPU no longer meets the selected free-memory/reserve policy; not launched.',flush=True)
            if a.done_fifo:
                with open(a.done_fifo,'w') as f:f.write(json.dumps({'exit_code':75})+'\n')
            return
        import fcntl
        lock=open(f'/tmp/domino_stage1_{os.getuid()}_gpu{a.gpu}.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu);env['WANDB_MODE']='disabled'
        env['DOMINO_GPU_MEMORY_LIMIT_MIB']=str(a.memory_budget_mib)
        for key in ('RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):env.pop(key,None)
        command=[sys.executable,'-u','-m','domino_action_free.train','--config',a.config,'--data-dir',a.data_dir,
                 '--output-root',a.checkpoint,'--eval-root',a.eval_dir]
        if a.ready_fifo:command+=['--ready-fifo',a.ready_fifo]
        process=subprocess.Popen(command,env=env)
        write_json(Path(a.log).with_suffix('.process.json'),{'pid':process.pid,'supervisor_pid':os.getpid(),'gpu':a.gpu,
                   'memory_policy':state['policy'],'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        code=process.wait()  # detached supervisor only; Codex never waits for training completion.
        write_json(Path(a.log).with_suffix('.exit.json'),{'exit_code':code,'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        if a.done_fifo:
            with open(a.done_fifo,'w') as f:f.write(json.dumps({'exit_code':code})+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/domino_action_free_stage1');p.add_argument('--worker',action='store_true')
    p.add_argument('--allow-shared',action='store_true',help='Explicitly authorized sharing based on free VRAM; leave existing processes untouched')
    p.add_argument('--memory-budget-mib',type=int,default=27648)
    p.add_argument('--reserve-mib',type=int,default=4096)
    p.add_argument('--retry-blocked',action='store_true',help='Archive only a previous never-started blocked launch status')
    for flag in ('log','wait-fifo','done-fifo','ready-fifo','config','data-dir','checkpoint','eval-dir'):p.add_argument('--'+flag)
    p.add_argument('--gpu',type=int);a=p.parse_args()
    if a.worker:return worker(a)
    root=Path.cwd();out=Path(a.output).resolve();status_path=out/'RUN_STATUS.json'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if status_path.exists():
        previous=json.loads(status_path.read_text())
        if not a.retry_blocked or previous.get('status') not in ('blocked_no_idle_gpu','blocked_insufficient_free_memory') or any(j.get('pid') for j in previous.get('jobs',{}).values()):
            raise ValueError('Only an explicitly retried never-started blocked status may be archived')
        archive=out/f'RUN_STATUS_before_{stamp}.json'
        if archive.exists():raise ValueError('Status archive already exists')
        status_path.rename(archive)
    state=snapshot(a.allow_shared,a.memory_budget_mib,a.reserve_mib)
    free=[g['index'] for g in sorted(state['gpus'],key=lambda g:(-g['free_mib'],g['index'])) if g['available']]
    status={'created_at':state['time'],'gpu_snapshot':state,'no_other_processes_stopped':True,'monitoring_checks':0,'jobs':{},'training_finished_waited':False}
    for method,name in [('B1','global'),('M1','motion')]:
        status['jobs'][method]={'state':'not_started','pid':None,'gpu':None,'session':None,'started_at':None,
          'config':str(root/f'configs/domino_action_free/stage1_{name}_ce.yaml'),
          'log':str(out/'logs'/f'{method}_{stamp}.log'),
          'output_dir':str(root/'checkpoints/domino_action_free_stage1'/method/stamp),
          'eval_dir':str(root/'eval/domino_action_free_stage1'/method/stamp),'first_step':None}
    (out/'logs').mkdir(parents=True,exist_ok=True)
    if not free:
        status['status']='blocked_insufficient_free_memory' if a.allow_shared else 'blocked_no_idle_gpu'
        for job in status['jobs'].values():
            job['reason']='No GPU meets the selected memory budget and reserve policy.'
            Path(job['log']).write_text(job['reason']+' No training process was launched.\n')
        write_json(status_path,status);print(json.dumps(status,indent=2));return
    for required in ('data/model_hashes.json','vq_mapping_v1/mapping_validation.json','tests.json'):
        if not (out/required).exists():raise ValueError('Missing prelaunch gate '+required)
    if not json.loads((out/'tests.json').read_text())['passed'] or not json.loads((out/'vq_mapping_v1/mapping_validation.json').read_text())['passed']:
        raise ValueError('Prelaunch gates failed')
    dependency=out/f'B1_completed_{stamp}.fifo'
    if len(free)==1:os.mkfifo(dependency)
    readers={}
    for i,(method,job) in enumerate(status['jobs'].items()):
        gpu=free[min(i,len(free)-1)];session=f'domino-stage1-{method}-{stamp}'
        ready=out/f'{method}_{stamp}.fifo';os.mkfifo(ready);readers[method]=os.open(ready,os.O_RDWR|os.O_NONBLOCK)
        command=[sys.executable,'-u','-m','domino_action_free.launch','--worker','--gpu',str(gpu),'--config',job['config'],
                 '--data-dir',str(out/'data'),'--checkpoint',job['output_dir'],'--eval-dir',job['eval_dir'],'--log',job['log'],'--ready-fifo',str(ready),
                 '--memory-budget-mib',str(a.memory_budget_mib),'--reserve-mib',str(a.reserve_mib)]
        if a.allow_shared:command+=['--allow-shared']
        if len(free)==1:command+=['--done-fifo' if i==0 else '--wait-fifo',str(dependency)]
        subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),shlex.join(command)],check=True)
        job.update(state='queued_after_B1' if len(free)==1 and i==1 else 'starting',gpu=gpu,session=session,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(status_path,status)
    # Exactly one bounded event wait and one PID/log check; no sleep or repeated polling.
    active=[fd for method,fd in readers.items() if status['jobs'][method]['state']!='queued_after_B1']
    readable,_,_=select.select(active,[],[],45)
    for method,job in status['jobs'].items():
        fd=readers[method]
        if fd in readable:
            message=json.loads(os.read(fd,65536).decode().splitlines()[0]);job['first_step']=message['first_step'];job['pid']=message['pid']
        record=Path(job['log']).with_suffix('.process.json')
        if record.exists():job['pid']=json.loads(record.read_text())['pid']
        if job['pid']:
            try:os.kill(job['pid'],0);job['alive']=True
            except ProcessLookupError:job['alive']=False
            job['state']='running' if job['alive'] else 'exited_during_startup'
        else:job['alive']=subprocess.run(['tmux','has-session','-t',job['session']],capture_output=True).returncode==0
        job['first_step_observed']=job['first_step'] is not None
        job['log_tail']=subprocess.run(['tail','-n','50',job['log']],capture_output=True,text=True).stdout
        os.close(fd)
    status.update(status='launched',monitoring_checks=1,checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(status_path,status);print(json.dumps(status,indent=2))


if __name__=='__main__':main()
