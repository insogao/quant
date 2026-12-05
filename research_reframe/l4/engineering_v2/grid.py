"""Spawn-safe serial queue; each GPU job is isolated in its own process."""
import argparse,json,subprocess,sys,time
from datetime import datetime,timezone

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--job'); args=parser.parse_args()
    from .job_specs import jobs,serializable
    if not args.run:
        print(json.dumps(serializable(),ensure_ascii=False,indent=2)); return
    from .trials import require_review,run_job,RUNS
    require_review()
    from ..process_lock import exclusive
    from ..common import CODE,write_json
    from .runtime import PauseRequested
    queue=jobs(); mapping={x['job']:x for x in queue}
    RUNS.mkdir(parents=True,exist_ok=True)
    if args.job:
        if args.job not in mapping: raise ValueError('Unknown registered 1M job')
        try:
            with exclusive(CODE/'runs/gpu_task.lock'): run_job(mapping[args.job],mapping)
        except PauseRequested: raise SystemExit(75)
        return
    from .resources import Monitor
    with exclusive(RUNS/'queue.lock'):
        from .shared_disk_gate import require_capacity
        require_capacity(RUNS)
        for item in queue:
            if (RUNS/'PAUSE.request').exists(): print('QUEUE_PAUSED',flush=True); return
            folder=RUNS/item['job']; folder.mkdir(parents=True,exist_ok=True)
            stamp=time.time_ns(); begin=time.perf_counter(); started=datetime.now(timezone.utc).isoformat()
            print('QUEUE_START',item['job'],started,flush=True)
            with (folder/f'stdout_{stamp}.log').open('x',encoding='utf8') as out,(folder/f'stderr_{stamp}.log').open('x',encoding='utf8') as err,Monitor() as monitor:
                result=subprocess.run([sys.executable,'-X','utf8','-u','-m','research_reframe.l4.engineering_v2.grid','--run','--job',item['job']],stdout=out,stderr=err)
            record=dict(job=item['job'],started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-begin,returncode=result.returncode,stdout=str(out.name),stderr=str(err.name),**monitor.result())
            write_json(folder/f'execution_session_{stamp}.json',record)
            if result.returncode==75: print('QUEUE_PAUSED',item['job'],flush=True); return
            if result.returncode: raise RuntimeError(f"Job {item['job']} failed ({result.returncode}); inspect {err.name}")
            print('QUEUE_COMPLETED',item['job'],record['seconds'],flush=True)
        from .grid_report import main as report
        report()
        write_json(RUNS/'all_done.json',dict(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),jobs=len(queue),stopped_before='10M research grid'))

if __name__=='__main__': main()
