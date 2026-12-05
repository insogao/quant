"""Transactional epoch state machine around the single production train loop."""
import copy,math,time
from dataclasses import dataclass,field,asdict
from pathlib import Path
from ..checkpoint import save,load,Periodic
from .identity import bind,verify,request_plan_sha256
from .engine import train

class PauseRequested(RuntimeError):
    """The current state has already been atomically committed."""
    pass

@dataclass
class Progress:
    epoch:int=0
    phase:str='train'
    offset:int=0
    global_optimizer_steps:int=0
    plan_sha256:str|None=None
    active:dict=field(default_factory=dict)
    train_result:dict=field(default_factory=dict)
    history:list=field(default_factory=list)
    best_score:float|None=None
    best_epoch:int|None=None
    bad_epochs:int=0
    pending_best:bool=False
    stop_reason:str|None=None

def plain_stats(stats):
    value=copy.copy(stats)
    value['loss_sum']=float(stats['loss_sum'])
    value['phase_seconds']=dict(stats.get('phase_seconds',{}))
    return value

class EpochRunner:
    def __init__(self,model,optimizer,reader,manifest,folder,make_requests,evaluate,epochs=8,patience=2,maximize=True,scheduler=None,checkpoint_seconds=1200,fault=None,epoch_committed=None,pause_file=None):
        self.model=model; self.optimizer=optimizer; self.reader=reader; self.manifest=manifest; self.folder=Path(folder)
        self.make_requests=make_requests; self.evaluate=evaluate; self.epochs=epochs; self.patience=patience; self.maximize=maximize; self.scheduler=scheduler; self.fault=fault; self.epoch_committed=epoch_committed
        self.periodic=Periodic(checkpoint_seconds); self.state=Progress(); self.last=self.folder/'last.pt'; self.best=self.folder/'best.pt'
        self.pause_file=Path(pause_file) if pause_file is not None else None
        self.folder.mkdir(parents=True,exist_ok=True); bind(self.folder/'run_manifest.json',manifest)
        if self.last.exists():
            saved=load(self.last,model,optimizer,scheduler,manifest=manifest); self.state=Progress(**saved['cursor'])
        self.train_calls=0; self.validation_calls=0
    def checkpoint(self,path=None):
        save(path or self.last,self.model,self.optimizer,asdict(self.state),self.scheduler,manifest=self.manifest)
    def failpoint(self,name):
        if self.fault is not None: self.fault(name,self.state)
    def pause_pending(self): return self.pause_file is not None and self.pause_file.exists()
    def pause_after_commit(self):
        if self.pause_pending(): raise PauseRequested('Pause requested; atomic checkpoint committed')
    def run(self):
        s=self.state
        while s.phase!='complete':
            if self.pause_pending(): self.checkpoint(); self.pause_after_commit()
            if s.phase=='train':
                if s.epoch>=self.epochs:
                    s.phase='complete'; s.stop_reason='maximum_epochs'; self.checkpoint(); break
                requests=self.make_requests(s.epoch); plan=request_plan_sha256(requests)
                if s.plan_sha256 is not None and s.plan_sha256!=plan: raise ValueError('Sampler plan changed since committed checkpoint')
                s.plan_sha256=plan; completed=sum(h['train']['optimizer_steps'] for h in s.history)
                def committed(cursor,stats):
                    s.offset=cursor; s.global_optimizer_steps=completed+stats['optimizer_steps']
                    if self.periodic.due() or self.fault is not None or self.pause_pending():
                        s.active=plain_stats(stats); self.checkpoint(); self.failpoint('prefetched_unconsumed'); self.pause_after_commit()
                self.train_calls+=1
                result=train(self.model,self.optimizer,self.reader,requests,start=s.offset,scheduler=self.scheduler,commit=committed,accumulated=s.active)
                s.active={}; s.train_result=result; s.offset=len(requests); s.global_optimizer_steps=completed+result['optimizer_steps']; s.phase='validation'
                self.checkpoint(); self.failpoint('epoch_end'); self.pause_after_commit()
            if s.phase=='validation':
                self.validation_calls+=1; metrics=self.evaluate(s.epoch); score=float(metrics['score'])
                if not math.isfinite(score): raise ValueError('Non-finite validation selection metric')
                improved=s.best_score is None or (score>s.best_score if self.maximize else score<s.best_score)
                if improved: s.best_score=score; s.best_epoch=s.epoch; s.bad_epochs=0; s.pending_best=True
                else: s.bad_epochs+=1
                s.history.append(dict(epoch=s.epoch,train=s.train_result,validation=metrics,global_optimizer_steps=s.global_optimizer_steps))
                s.phase='after_validation'; self.checkpoint(); self.pause_after_commit()
            if s.phase=='after_validation':
                # If killed after committing the validation decision but before
                # saving best, replay only this idempotent write, never training.
                if s.pending_best:
                    self.failpoint('before_best_commit')
                    self.checkpoint(self.best); s.pending_best=False; self.checkpoint()
                self.failpoint('after_validation')
                if self.epoch_committed is not None: self.epoch_committed(s.epoch,s.history[-1])
                early=self.patience is not None and s.bad_epochs>=self.patience
                if early or s.epoch+1>=self.epochs:
                    s.phase='complete'; s.stop_reason='early_stopping' if early else 'maximum_epochs'; self.checkpoint()
                    if early: self.failpoint('early_stop')
                else:
                    s.epoch+=1; s.phase='train'; s.offset=0; s.plan_sha256=None; s.train_result={}; self.checkpoint()
        self.model.eval()
        result=dict(best_score=s.best_score,best_epoch=s.best_epoch,epochs=len(s.history),global_optimizer_steps=s.global_optimizer_steps,stop_reason=s.stop_reason,history=s.history)
        bind(self.folder/'done.json',self.manifest,result=result)
        return result
