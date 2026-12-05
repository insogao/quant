"""Authorized F1->F2->F3 serial queue. F1 failure is an unconditional stop."""
import argparse,json,subprocess,sys,time
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path
from ..common import CODE,write_json,sha256,budget
from ..process_lock import exclusive
from .config import TrialConfig
from .trials import run_job,require_review
from .resources import Monitor
from .recovery import completed,immutable_json,cuda_failure,reserve_cuda_retry,check_prior_cuda_failure

ROOT=CODE/'runs/stage_F'; OLD=CODE/'runs/grid_E_v12'

def specs():
    base=TrialConfig(scope='stage_F',dtype='float16',workers=4,prefetch_factor=2,power_mode='quiet_user_confirmed')
    f1=[dict(job='negative_F1',config=replace(base,random_labels=True),external_pretrained=str(OLD/'pre_100/best.pt'))]
    f2=[dict(job='fold24_pre_100',config=replace(base,fold=2024,kind='pretrain',mode='F0',epochs=3))]
    for mode in ['F1','F2']: f2.append(dict(job='fold24_pre_100_'+mode,pretrained='fold24_pre_100',config=replace(base,fold=2024,mode=mode)))
    f2.extend([dict(job='fold24_F0',config=replace(base,fold=2024,mode='F0')),dict(job='fold24_random_frozen_F1',config=replace(base,fold=2024,random_frozen=True))])
    f3=[]
    for seed in [20261128,20261129]:
        pre=f'pre_100_10M_s{seed}'; config=replace(base,size='10M',day_micro=512,seed=seed)
        f3.append(dict(job=pre,config=replace(config,kind='pretrain',mode='F0',epochs=3)))
        f3.append(dict(job=f'pre_100_10M_F2_s{seed}',pretrained=pre,config=replace(config,mode='F2')))
        if seed==20261128: f3.append(dict(job='pre_100_10M_F1',pretrained=pre,config=replace(config,mode='F1')))
        f3.append(dict(job=f'F0_10M_s{seed}',config=replace(config,mode='F0')))
    return dict(F1=f1,F2=f2,F3=f3)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job');args=parser.parse_args();require_review(scope='stage_F')
    stages=specs(); mapping={s['job']:s for q in stages.values() for s in q}; ROOT.mkdir(parents=True,exist_ok=True)
    if args.job:
        from .runtime import PauseRequested
        try:
            with exclusive(CODE/'runs/gpu_task.lock'): run_job(mapping[args.job],mapping,ROOT)
        except PauseRequested: raise SystemExit(75)
        return
    with exclusive(ROOT/'queue.lock'):
        for name,queue in stages.items():
            if name=='F2' and not all(completed(s,mapping,ROOT) for s in queue):
                from .stage_f_prepare import prepare
                prepare()
            pending=list(queue)
            while pending:
                spec=pending.pop(0)
                if completed(spec,mapping,ROOT):
                    print('SKIP_COMPLETED',spec['job'],flush=True);continue
                if (ROOT/'PAUSE.request').exists(): print('PAUSED',flush=True);return
                folder=ROOT/spec['job'];folder.mkdir(parents=True,exist_ok=True);stamp=time.time_ns(); start=time.perf_counter()
                check_prior_cuda_failure(folder)
                budget();print('START',name,spec['job'],flush=True)
                with (folder/f'stdout_{stamp}.log').open('x',encoding='utf8') as out,(folder/f'stderr_{stamp}.log').open('x',encoding='utf8') as err,Monitor() as monitor:
                    child=subprocess.run([sys.executable,'-X','utf8','-u','-m','research_reframe.l4.engineering_v2.stage_f','--job',spec['job']],stdout=out,stderr=err)
                write_json(folder/f'session_{stamp}.json',dict(seconds=time.perf_counter()-start,returncode=child.returncode,stdout=out.name,stderr=err.name,**monitor.result()))
                if child.returncode==75: print('PAUSED',flush=True);return
                if child.returncode:
                    if cuda_failure(err.name) and reserve_cuda_retry(folder,err.name):
                        print('CUDA_RETRY_ONCE',spec['job'],flush=True);pending.insert(0,spec);continue
                    raise RuntimeError('Stage F job failed: '+err.name)
            if name=='F1':
                done=json.loads((ROOT/'negative_F1/done.json').read_text())['result']; best=next(h for h in done['history'] if h['epoch']==done['best_epoch'])['validation']['all']
                result=dict(passed=abs(best['ic'])<2*best['se'],ic=best['ic'],se=best['se'],best_epoch=done['best_epoch']+1)
                path=ROOT/'F1_GATE.json'
                immutable_json(path,result)
                print('F1_RESULT',json.dumps(result),flush=True)
                if not result['passed']: print('STOPPED_F1_NEGATIVE_CONTROL_FAILED',flush=True);return
            if name in ['F2','F3']:
                from .stage_f_report import report
                report(name,queue)
            print('STAGE_COMPLETED',name,flush=True)
        path=ROOT/'all_done.json'
        value=json.loads(path.read_text()) if path.exists() else dict(completed_utc=datetime.now(timezone.utc).isoformat(),stopped_before='50M and test years')
        if value.get('stopped_before')!='50M and test years': raise ValueError('Completion identity mismatch')
        immutable_json(path,value)

if __name__=='__main__': main()
