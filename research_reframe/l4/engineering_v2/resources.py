import os,shutil,subprocess,threading,time
from datetime import datetime,timezone
import numpy as np
import psutil

def tree_memory():
    parent=psutil.Process(); processes=[parent]+parent.children(recursive=True); rss=0; private=0
    for p in processes:
        try:
            info=p.memory_info(); rss+=info.rss; private+=getattr(info,'private',0)
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    return dict(tree_rss=rss,tree_private=private,available=psutil.virtual_memory().available,processes=len(processes))

def enforce_tree_limit():
    memory=tree_memory()
    limit=min(float(os.environ.get('L4_TREE_LIMIT_GIB','12')),12)
    if memory['tree_rss']>=limit*2**30: raise MemoryError(f'L4 process-tree RSS reached {limit:g} GiB; stopping before more data')
    return memory

class Monitor:
    def __enter__(self):
        self.stop=threading.Event(); self.records=[]; self.baseline=tree_memory(); command=shutil.which('nvidia-smi')
        import torch
        if torch.cuda.is_initialized(): torch.cuda.reset_peak_memory_stats()
        def run():
            while not self.stop.is_set():
                rec=tree_memory()
                if command:
                    out=subprocess.run([command,'--query-gpu=utilization.gpu,power.draw,clocks.sm,clocks.max.sm,power.limit,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    try:
                        fields=[v.strip() for v in out.stdout.strip().splitlines()[0].split(',')]
                        def number(value): return None if value in ['[N/A]','N/A','[Not Supported]'] else float(value)
                        rec.update(timestamp=datetime.now(timezone.utc).isoformat(),gpu_utilization=number(fields[0]),power_draw=number(fields[1]),clocks_sm=number(fields[2]),clocks_max_sm=number(fields[3]),power_limit=number(fields[4]),temperature_gpu=number(fields[5]),clocks_throttle_reasons_active=fields[6])
                    except (ValueError,IndexError): pass
                self.records.append(rec); self.stop.wait(.5)
        self.thread=threading.Thread(target=run,daemon=True); self.thread.start(); return self
    def __exit__(self,*args): self.stop.set(); self.thread.join()
    def result(self):
        values=self.records or [self.baseline]
        gpu=[{k:v for k,v in r.items() if k not in ['tree_rss','tree_private','available','processes']} for r in values if 'gpu_utilization' in r]
        summary={}
        for key in ['clocks_sm','clocks_max_sm','power_draw','power_limit','temperature_gpu']:
            numbers=[r[key] for r in gpu if r.get(key) is not None]
            summary[key]=dict(min=min(numbers),max=max(numbers),mean=float(np.mean(numbers))) if numbers else None
        import torch
        return dict(mean_gpu_utilization=float(np.mean([r['gpu_utilization'] for r in gpu])) if gpu else None,peak_tree_rss=max(r['tree_rss'] for r in values),peak_tree_private=max(r['tree_private'] for r in values),baseline_tree_rss=self.baseline['tree_rss'],peak_incremental_tree_rss=max(r['tree_rss'] for r in values)-self.baseline['tree_rss'],minimum_system_available=min(r['available'] for r in values),monitor_samples=len(values),gpu_state_samples=gpu,gpu_state_summary=summary,power_mode=os.environ.get('L4_POWER_MODE','unspecified'),peak_allocated=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None,memory_note='RSS summed over process tree (shared DLL/mapped pages may be counted repeatedly); private is Windows committed private bytes, not resident RAM. N/A GPU fields retained as null.')
