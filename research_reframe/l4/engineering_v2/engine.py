"""One production training loop for profiling, speed trials and future grids.

1024 supervised/core-day samples per optimizer update. Worker submission is not
consumption: cursor advances only after backward and checkpointable boundaries
are optimizer boundaries. No per-microbatch CPU tensor materialization.
"""
import time
import torch
from ..model import intra_loss,cross_loss,masked_mse
from .data import to_device

def loss_value(model,value,extra,request):
    if request['objective']=='frozen':
        z,seen,valid=value; z=torch.where(valid[...,None],z,model.day_mask)
        pred=model.head(model.across(z,seen)).squeeze(-1)
        if request.get('rank_loss',False):
            from ..grid_metrics import differentiable_rank_loss
            return differentiable_rank_loss(pred.float(),extra['target']),dict(supervised=len(pred))
        return (pred.float()-extra['target']).square().mean(),dict(supervised=len(pred))
    x,mask,meta,board=value
    def repeated_windows():
        ids=extra['windows']; valid=ids>=0; index=ids.clamp_min(0).flatten()
        repeated=[t.index_select(0,index).reshape(*ids.shape,*t.shape[1:]) for t in value]
        repeated[1]=repeated[1]&valid[...,None,None,None]
        return tuple(repeated)
    if request['objective']=='fine':
        if request.get('repeat_daily'): pred=model(*repeated_windows())
        else:
            z,observed=model.daily(x,mask,meta,board)
            pred=model.shared_predict(z,observed,extra['windows'])
        return (pred.float()-extra['target']).square().mean(),dict(supervised=pred.numel())
    branch=request.get('pre_branch','joint'); core=extra['core']
    global_ssl='ssl_denominators' in extra
    daily=None
    if branch in ['intra','joint']:
        if global_ssl:
            cx,cm,ct,cb=(t.index_select(0,core) for t in value); cx,cm=model.patches(cx,cm)
            _,h,_=model.daily(cx,cm,ct,cb,hidden=extra['ssl_hidden'],states=True)
            prediction=model.reconstruct(h).reshape_as(cx); active=cm&extra['ssl_hidden'][:,:,None,None]
            daily=((prediction[...,:6].float()-cx[...,:6].float()).square()*active).sum()/extra['ssl_denominators'][0]*(request['total']/request['count'])
        else: daily=intra_loss(model,*(t.index_select(0,core) for t in value))
    if branch=='intra': return daily,dict(daily=len(core),cross=0)
    windows=extra['windows']
    if len(windows):
        if request.get('repeat_daily') and not global_ssl:
            cross=cross_loss(model,*repeated_windows())
            cross=cross*(len(windows)/max(request['cross_total'],1))*(request['total']/request['count'])
            return cross if daily is None else daily+cross,dict(daily=len(core) if daily is not None else 0,cross=len(windows))
        target_day=extra['ssl_target_day'] if global_ssl else torch.randint(1,windows.shape[1],(len(windows),),device=x.device)
        patch=extra['ssl_patch'] if global_ssl else torch.randint(1,model.token_count,(len(windows),),device=x.device)
        if request.get('repeat_daily'):
            repeated=repeated_windows(); z,observed=model.daily(*(v.flatten(0,1) for v in repeated))
            cross_windows=torch.arange(windows.numel(),device=x.device).reshape_as(windows)
        else:
            z,observed=model.daily(x,mask,meta,board); cross_windows=windows
        pred=model.shared_cross(z,observed,cross_windows,patch,target_day).reshape(-1,model.patch_minutes,8)
        ar=torch.arange(len(patch),device=x.device)
        target_rows=windows[ar,target_day]; present=target_rows>=0
        px,pm=model.patches(x.index_select(0,target_rows.clamp_min(0)),mask.index_select(0,target_rows.clamp_min(0)))
        pm=pm&present[:,None,None,None]
        if global_ssl: cross=((pred[...,:6].float()-px[ar,patch,:,:6].float()).square()*pm[ar,patch]).sum()/extra['ssl_denominators'][1]*(request['total']/request['count'])
        else:
            cross=masked_mse(pred[...,:6],px[ar,patch,:,:6],pm[ar,patch])
            cross=cross*(len(windows)/max(request['cross_total'],1))*(request['total']/request['count'])
    else: cross=model.day_mask.sum()*0
    return cross if daily is None else daily+cross,dict(daily=len(core) if daily is not None else 0,cross=len(windows))

def train(model,optimizer,reader,requests,start=0,checkpoint=None,diagnostic=False,profiler=None,log_every=100,scheduler=None,commit=None,accumulated=None):
    model.train(); optimizer.zero_grad(set_to_none=True)
    device=next(model.parameters()).device; cuda=device.type=='cuda'; previous=accumulated or {}
    aggregate=torch.zeros((),device=device).fill_(previous.get('loss_sum',0.)); logical_loss=torch.zeros((),device=device)
    microsteps=previous.get('microsteps',0); optimizer_steps=previous.get('optimizer_steps',0); samples=previous.get('samples',0); unique_days=previous.get('encoded_day_visits',0); phases=dict(previous.get('phase_seconds',{}))
    for key in ['data_wait','host_to_device','forward','backward','optimizer']: phases.setdefault(key,0.)
    from .ssl_global import items as ssl_items
    begin=time.perf_counter(); iterator=iter(ssl_items(model,reader,requests,start)); last_log=begin
    def phase(name,fn,component=None):
        if diagnostic and cuda: torch.cuda.synchronize()
        t=time.perf_counter()
        with torch.profiler.record_function((component+'/' if component else '')+name): result=fn()
        if diagnostic and cuda: torch.cuda.synchronize()
        elapsed=time.perf_counter()-t; phases[name]+=elapsed
        if component:
            key=component+'_'+name; phases[key]=phases.get(key,0.)+elapsed
        return result
    for cursor in range(start,len(requests)):
        req=requests[cursor]
        if profiler is not None and hasattr(profiler,'microstep'): profiler.microstep(cursor,req)
        item=phase('data_wait',lambda:next(iterator))
        def copy(): return to_device(item,device),{k:v.to(device,non_blocking=True) for k,v in item['extra'].items()}
        value,extra=phase('host_to_device',copy)
        branches=[None]
        if req['objective']=='pre':
            branches=[req['pre_component']] if req.get('pre_component') else ['intra','cross']
        for branch in branches:
            local=dict(req,pre_branch=branch) if branch is not None else req
            def forward():
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=cuda): return loss_value(model,value,extra,local)[0]
            loss=phase('forward',forward,branch)
            # Fail on device before committing an optimizer update. Only one
            # pretraining branch's graph is retained at a time.
            torch._assert_async(torch.isfinite(loss),'Non-finite training loss')
            weight=req['count']/req['total']; phase('backward',lambda:(loss*weight).backward(),branch)
            logical_loss+=loss.detach()*weight
        microsteps+=1; samples+=req['count']; unique_days+=len(req['rows']) if req['objective']!='frozen' else 0
        if req['last']:
            def update():
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True); optimizer.step()
                if scheduler is not None: scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            phase('optimizer',update); aggregate+=logical_loss; logical_loss.zero_(); optimizer_steps+=1
            if checkpoint is not None: checkpoint(cursor+1,optimizer_steps)
            if commit is not None: commit(cursor+1,dict(optimizer_steps=optimizer_steps,microsteps=microsteps,samples=samples,encoded_day_visits=unique_days,loss_sum=aggregate,seconds=previous.get('seconds',0.)+time.perf_counter()-begin,phase_seconds=phases))
            if profiler is not None: profiler.step()
            if optimizer_steps%log_every==0:
                if cuda: torch.cuda.synchronize()
                elapsed=time.perf_counter()-begin
                print('TRAIN',optimizer_steps,'samples',samples,'loss',float(aggregate/optimizer_steps),'seconds',round(elapsed,2),flush=True); last_log=time.perf_counter()
    if cuda: torch.cuda.synchronize()
    elapsed=previous.get('seconds',0.)+time.perf_counter()-begin
    return dict(seconds=elapsed,samples=samples,microsteps=microsteps,optimizer_steps=optimizer_steps,encoded_day_visits=unique_days,samples_per_second=samples/max(elapsed,1e-12),loss_sum=float(aggregate),mean_loss=float(aggregate/max(optimizer_steps,1)),phase_seconds=phases,phase_note='synchronized diagnostic' if diagnostic else 'CPU dispatch/wait times; GPU asynchronous; not disjoint GPU durations')

@torch.no_grad()
def evaluate_ssl(model,reader,requests):
    model.eval(); total=torch.zeros((),device='cuda'); logical=0; start=time.perf_counter()
    from .ssl_global import items as ssl_items
    for req,item in zip(requests,ssl_items(model,reader,requests)):
        value=to_device(item); extra={k:v.to('cuda',non_blocking=True) for k,v in item['extra'].items()}
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=loss_value(model,value,extra,req)[0]
        torch._assert_async(torch.isfinite(loss),'Non-finite SSL validation loss')
        total+=loss.detach()*(req['count']/req['total']); logical+=int(req['last'])
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start,loss=float(total/max(logical,1)),rows=sum(r['count'] for r in requests))
