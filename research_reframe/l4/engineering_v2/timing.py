import time
import torch

class Timing:
    def __init__(self): self.events=[]; self.cpu={}
    def cuda(self,name,fn):
        begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        with torch.profiler.record_function(name): begin.record(); result=fn(); end.record()
        self.events.append((name,begin,end)); return result
    def items(self,source):
        iterator=iter(source)
        while True:
            begin=time.perf_counter()
            try: item=next(iterator)
            except StopIteration: break
            self.cpu['data_wait']=self.cpu.get('data_wait',0.)+time.perf_counter()-begin
            self.cpu['worker_read']=self.cpu.get('worker_read',0.)+item.get('read_seconds',0.)
            yield item
    def result(self):
        torch.cuda.synchronize(); out=dict(self.cpu)
        for name,begin,end in self.events: out[name]=out.get(name,0.)+begin.elapsed_time(end)/1000
        return out
