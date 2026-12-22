"""One detached mirror download followed by the existing frozen IDM diagnosis."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def now():return datetime.now(timezone.utc).isoformat()


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def event(root,**fields):
    path=root/'RUN_STATUS.json';value=json.loads(path.read_text())
    if fields.get('status')=='running':value.pop('error',None)
    value.update(updated_at=now(),**fields);write(path,value);print(json.dumps(fields),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--plan',type=Path);a=p.parse_args();root=a.root
    plan=json.loads((a.plan or root/'MIRROR_SWITCH.json').read_text())
    download_log=Path(plan.get('download_log',str(root/'fetch_mirror.log')))
    controller_log=Path(plan.get('controller_log',str(root/'mirror_controller.log')))
    try:
        event(root,status='running',stage='downloading_idm_via_mirror',pid=os.getpid(),session=os.getsid(0),
            controller_pid=os.getpid(),controller_session=os.getsid(0),download_endpoint='https://hf-mirror.com',
            training_started=False,gpu_allocated=False,log=str(controller_log),download_log=str(download_log))
        env=os.environ.copy();env['HF_ENDPOINT']='https://hf-mirror.com'
        with download_log.open('ab',buffering=0) as log:
            child=subprocess.Popen(plan['download_command'],env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(root/'FETCH_MIRROR_LAUNCH.json',dict(pid=child.pid,session=child.pid,started_at=now(),
            endpoint=env['HF_ENDPOINT'],command=plan['download_command'],log=str(download_log)))
        event(root,download_pid=child.pid,download_session=child.pid)
        code=child.wait()  # Event-driven child wait in detached controller, no polling loop.
        if code:raise RuntimeError(f'Mirror download exited {code}; partial files retained; inspect {download_log.name}')
        cfg=json.loads((root/'config.json').read_text())
        provenance=Path(cfg['idm_base'])/'source_provenance.json'
        if not provenance.exists():raise RuntimeError('Downloader did not produce verified provenance')
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True)
        resources=[[s.strip() for s in line.split(',')] for line in raw.strip().splitlines()]
        choices=[r for r in resources if r[1]!='GPU-aa132e2c-447d-956e-bb3e-9264bccbbdc1' and int(r[2])>=34096]
        if not choices:
            event(root,status='resource_unavailable',stage='download_verified',next_step='Launch existing diagnostic when a GPU has 34096 MiB free; all scores retained.');return
        gpu=min(choices,key=lambda r:(int(r[3]),-int(r[2])))
        cfg.update(fetch_pid=child.pid,gpu=int(gpu[0]),gpu_uuid=gpu[1],download_endpoint=env['HF_ENDPOINT'])
        write(root/'config.json',cfg)
        env.update(CUDA_VISIBLE_DEVICES=gpu[1],PYTHONPATH=str(root/'code_resume')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
            PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
        event(root,stage='starting_existing_diagnostic',gpu=int(gpu[0]),gpu_uuid=gpu[1],log=str(root/'run.log'))
        with (root/'run.log').open('ab',buffering=0) as log:
            worker=subprocess.Popen([sys.executable,'-m','natural_language_idm.paired_probe','--out',str(root)],env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(root/'POST_MIRROR_DIAGNOSTIC_LAUNCH.json',dict(pid=worker.pid,session=worker.pid,gpu=int(gpu[0]),
            started_at=now(),log=str(root/'run.log'),reuses='FWM_CONTROL_REWARDS.json'))
        exit_code=worker.wait()
        write(root/'MIRROR_CONTROLLER_RESULT.json',dict(finished_at=now(),diagnostic_exit_code=exit_code))
    except BaseException as exc:
        event(root,status='failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
