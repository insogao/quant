"""Stage D only. No path that reads test labels or computes test metrics."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import polars as pl
import torch
from .common import DATA,CODE,attempt,write_json,budget
from .store import Store
from .model import L4,intra_loss,cross_loss,CONFIGS
from .checkpoint import save,load,Periodic
from ..ranking_v2 import SEED,daily_ic
from ..benchmark import hac
from .loading import prefetch,cpu_batch,cpu_cached
from .fast_inference import DailyCache,predict as fast_predict,cached_cross_loss
from .grid_metrics import daily_order,differentiable_rank_loss,validation_metrics

def seed():
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4)

def parallel_loading():
    import os
    return os.environ.get('L4_PARALLEL_LOADER','1')=='1'

def daily_batches(store,rows,batch,window=False):
    def requests():
        for pos in range(0,len(rows),batch): yield rows[pos:pos+batch]
    with prefetch(requests(),lambda r,pin:cpu_batch(store,r,window=window,pin=pin),enabled=parallel_loading()) as stream:
        for pos,value in zip(range(0,len(rows),batch),stream): yield pos,rows[pos:pos+batch],value

def evaluation_batches(store,cache,observed,rows,batch,mode,k):
    def requests():
        for pos in range(0,len(rows),batch): yield rows[pos:pos+batch]
    def read(r,pin):
        return cpu_cached(store,cache,observed,r,k,pin) if mode=='F1' else cpu_batch(store,r,k=k,pin=pin)
    with prefetch(requests(),read,enabled=parallel_loading()) as stream:
        for requested,value in zip(requests(),stream): yield requested,value

def training_batches(store,days,ends,fit,endpoints,rng,start,steps,per_epoch,batch):
    for epoch in range(start//per_epoch,math.ceil(steps/per_epoch)):
        first=max(start,epoch*per_epoch); last=min(steps,(epoch+1)*per_epoch)
        if first==epoch*per_epoch and first:
            days[:]=rng.permutation(fit); ends[:]=rng.permutation(endpoints)
        def requests():
            for step in range(first,last):
                i=step%per_epoch
                yield (days[i*batch:(i+1)*batch],ends[i*len(ends)//per_epoch:(i+1)*len(ends)//per_epoch])
        def read(pair,pin): return cpu_batch(store,pair[0],window=False,pin=pin)+cpu_batch(store,pair[1],pin=pin)
        with prefetch(requests(),read,enabled=parallel_loading()) as stream:
            for step,value in zip(range(first,last),stream): yield step,value

def fine_batches(store,cache,observed,model,rows,order,offset,batch,mode,k,microbatch):
    micro=batch if mode=='F1' else (microbatch or (128 if model.size=='1M' else 32))
    def requests():
        for pos in range(offset,len(rows),batch):
            ix=order[pos:pos+batch]
            for j in range(0,len(ix),micro): yield pos,ix[j:j+micro]
    # Requests can be regenerated without RNG; the yielded metadata owns no cursor.
    def read(request,pin):
        pos,sub=request
        return cpu_cached(store,cache,observed,rows[sub],k,pin) if mode=='F1' else cpu_batch(store,rows[sub],k=k,pin=pin)
    with prefetch(requests(),read,enabled=parallel_loading()) as stream:
        for (pos,sub),value in zip(requests(),stream): yield pos,sub,value

def pretrain_validation(store,model,valid,endpoints,batch,full=False):
    was_training=model.training; model.eval()
    if not full: valid=valid[:batch]; endpoints=endpoints[:max(1,batch//5)]
    daily_sum=0.; cross_sum=0.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
        torch.manual_seed(SEED+25)
        for start,rows,value in daily_batches(store,valid,batch):
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=intra_loss(model,*value)
            daily_sum+=float(loss)*len(rows)
        width=max(1,batch//5)
        if full:
            cached=DailyCache(store,model,endpoints)
            for start in range(0,len(endpoints),width):
                rows=endpoints[start:start+width]
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=cached_cross_loss(store,model,cached,rows)
                cross_sum+=float(loss)*len(rows)
        else:
            for start,rows,value in daily_batches(store,endpoints,width,window=True):
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=cross_loss(model,*value)
                cross_sum+=float(loss)*len(rows)
    model.train(was_training)
    return daily_sum/max(1,len(valid))+cross_sum/max(1,len(endpoints))

def pretrain(store,out,steps=200,size='1M',batch=128,coverage=1.,patch_minutes=15,no_scale=False):
    wall_start=time.perf_counter()
    full=steps==0
    job=f'{out.name}_pretrain'; attempt('started',job,size=size,coverage=coverage,steps=steps)
    seed(); model=L4(size,patch_minutes=patch_minutes,no_scale=no_scale).cuda(); opt=model.optimizer('F0')
    fit,valid=store.split_pretrain(); endpoints=store.endpoints(fit); endpoints=endpoints[store.days[endpoints]>=19]
    if coverage<1:
        import hashlib
        chosen=np.array([int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')/2**64<coverage for s in store.symbols])
        fit=fit[chosen[store.sid[fit]]]; endpoints=endpoints[chosen[store.sid[endpoints]]]
    per_epoch=math.ceil(len(fit)/batch)
    if steps==0: steps=3*per_epoch
    validation_endpoints=store.endpoints(valid)
    validation_endpoints=validation_endpoints[store.days[validation_endpoints]>=int(store.days[valid].min())+19]
    # Prevent windows crossing the fitting start boundary; missing history stays masked.
    rng=np.random.default_rng(SEED); days=rng.permutation(fit); ends=rng.permutation(endpoints)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(steps,1)); periodic=Periodic(); start=0
    ckpt=out/'pretrain_last.pt'
    losses=[]
    pre_validation=[]; best_score=float('inf')
    if ckpt.exists():
        state=load(ckpt,model,opt,schedule); start=state['cursor']['step']; losses=state.get('losses',[])
        days=state['cursor']['day_order']; ends=state['cursor']['endpoint_order']
        if 'sampler_rng' in state: rng.bit_generator.state=state['sampler_rng']
        pre_validation=state.get('pre_validation',[]); best_score=state.get('best_score',best_score)
        if start==steps and (out/'pretrain.json').exists():
            if full: model.load_state_dict(torch.load(out/'pretrain_best.pt',map_location='cpu',weights_only=False)['model'])
            return model
    for step,loaded in training_batches(store,days,ends,fit,endpoints,rng,start,steps,per_epoch,batch):
        local_step=step%per_epoch
        a=days[local_step*batch:(local_step+1)*batch]
        # Cross branch amortized over the two streams: windows/day ratio is ~1/5.
        b=ends[local_step*len(ends)//per_epoch:(local_step+1)*len(ends)//per_epoch]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=intra_loss(model,*loaded[:4])+cross_loss(model,*loaded[4:])
        assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); schedule.step()
        losses.append(float(loss.detach()))
        if full and (step+1)%per_epoch==0:
            value=pretrain_validation(store,model,valid,validation_endpoints,batch,True)
            pre_validation.append(dict(epoch=(step+1)//per_epoch,loss=value))
            if value<best_score:
                best_score=value; save(out/'pretrain_best.pt',model,opt,dict(step=step+1),schedule)
        if periodic.due(): save(ckpt,model,opt,dict(step=step+1,day_order=days,endpoint_order=ends),schedule,losses=losses,sampler_rng=rng.bit_generator.state,pre_validation=pre_validation,best_score=best_score)
        if (step+1)%25==0: print('PRETRAIN',step+1,losses[-1],flush=True)
    save(ckpt,model,opt,dict(step=steps,day_order=days,endpoint_order=ends),schedule,losses=losses,sampler_rng=rng.bit_generator.state,pre_validation=pre_validation,best_score=best_score)
    if full: model.load_state_dict(torch.load(out/'pretrain_best.pt',map_location='cpu',weights_only=False)['model'])
    vl=best_score if full else pretrain_validation(store,model,valid,validation_endpoints,batch)
    result=dict(size=size,steps=steps,seconds=time.perf_counter()-wall_start,day_samples=min(steps*batch,len(fit)),windows_per_epoch=len(ends),fit_days=len(fit),fit_stocks=len(np.unique(store.sid[fit])),windows=len(ends),loss_first=float(np.mean(losses[:20])),loss_last=float(np.mean(losses[-20:])),self_supervised_validation_loss=vl,pre_validation=pre_validation)
    write_json(out/'pretrain.json',result); attempt('completed',job,**result); return model

def cache_daily(store,model,out,batch=1024):
    wall_start=time.perf_counter()
    path=out/'daily.f32'; shape=(len(store.index),model.d)
    if (out/'daily_valid.npy').exists():
        return np.memmap(path,dtype='float32',mode='r',shape=shape),np.load(out/'daily_valid.npy')
    if not path.exists():
        with path.open('xb') as f: f.truncate(int(np.prod(shape))*4)
    cache=np.memmap(path,dtype='float32',mode='r+',shape=shape); valid=np.zeros(len(store.index),bool)
    # Only train/validation history is encoded. No 2025+ input access for the pilot.
    rows=np.flatnonzero(store.index['date'].dt.year().to_numpy()<2025)
    model.eval()
    with torch.no_grad():
        for pos,ix,value in daily_batches(store,rows,batch):
            with torch.autocast('cuda',dtype=torch.bfloat16): z,ok=model.daily(*value)
            cache[ix]=z.float().cpu().numpy(); valid[ix]=ok.cpu().numpy()
            if pos%(batch*500)==0: print('CACHE',pos,len(rows),flush=True); budget()
            if pos%(batch*100)==0: store.remap()
    cache.flush(); np.save(out/'daily_valid.npy',valid)
    write_json(out/'cache.json',dict(days=len(rows),seconds=time.perf_counter()-wall_start,bytes=path.stat().st_size))
    return cache,valid

def cached_batch(store,cache,observed,rows,model,k=20):
    ids=store.windows(rows,k); ok=ids>=0; take=ids.clip(0)
    z=torch.from_numpy(np.array(cache[take])).cuda(); valid=torch.from_numpy(observed[take]&ok).cuda()
    z=torch.where(torch.from_numpy(ok).cuda()[...,None],z,model.day_mask)
    return z,valid

def finetune(store,model,out,cache,observed,random_labels=False,epochs=1,max_steps=0,mode='F1',horizon=5,k=20,rank_loss=False,microbatch=None):
    wall_start=time.perf_counter()
    job=f'{out.name}_'+('random_control' if random_labels else mode)
    if (out/(job+'.json')).exists(): return json.loads((out/(job+'.json')).read_text())
    attempt('started',job,epochs=epochs,mode=mode,horizon=horizon)
    seed(); model.configure(mode); opt=model.optimizer(mode); tr=store.supervised('train',horizon); va=store.supervised('valid',horizon)
    rows=tr['row'].to_numpy(); target=tr['target'].to_numpy().copy(); days=tr['day_id'].to_numpy(); rng=np.random.default_rng(SEED)
    if random_labels:
        for day in np.unique(days):
            ix=np.flatnonzero(days==day); target[ix]=rng.permutation(target[ix])
    batch=1024; total=epochs*math.ceil(len(rows)/batch); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total)
    periodic=Periodic(); last=out/(job+'_last.pt'); start_epoch=0; offset=0; order=None
    losses=[]; validation=[]; best=-float('inf'); patience=0
    if last.exists():
        state=load(last,model,opt,scheduler); start_epoch=state['cursor']['epoch']; offset=state['cursor']['offset']; order=state['cursor']['order']
        losses=state.get('losses',[]); validation=state.get('validation',[]); best=state.get('best',best); patience=state.get('patience',0)
        if 'sampler_rng' in state: rng.bit_generator.state=state['sampler_rng']
    for epoch in range(start_epoch,epochs):
        train_start=time.perf_counter()
        if order is None: order=daily_order(days,rng) if rank_loss else rng.permutation(len(rows))
        model.train()
        for pos,sub,loaded in fine_batches(store,cache,observed,model,rows,order,offset,batch,mode,k,microbatch):
            ix=order[pos:pos+batch]
            if sub[0]==ix[0]: opt.zero_grad(set_to_none=True); batch_loss=0.
            micro=batch if mode=='F1' else (microbatch or (128 if model.size=='1M' else 32))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if mode=='F1':
                    z,valid,ok=loaded; z=torch.where(ok[...,None],z,model.day_mask); pred=model.head(model.across(z,valid)).squeeze(-1)
                else: pred=model(*loaded)
                loss=(differentiable_rank_loss(pred.float(),torch.from_numpy(target[sub]).cuda()) if rank_loss else (pred.float()-torch.from_numpy(target[sub]).cuda()).square().mean())*len(sub)/len(ix)
            assert torch.isfinite(loss); loss.backward(); batch_loss+=float(loss.detach())
            if sub[-1]!=ix[-1]: continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); scheduler.step(); losses.append(batch_loss)
            if periodic.due(): save(last,model,opt,dict(epoch=epoch,offset=pos+batch,order=order),scheduler,losses=losses,validation=validation,best=best,patience=patience,sampler_rng=rng.bit_generator.state)
            if max_steps and len(losses)>=max_steps: break
        train_seconds=time.perf_counter()-train_start
        model.eval(); predictions=[]; infer_start=time.perf_counter()
        if mode in ['F0','F2']:
            predicted,fast_evidence=fast_predict(store,model,va['row'].to_numpy(),k)
            predictions=[predicted]
        else:
            with torch.no_grad():
                infer_batch=4096 if mode=='F1' else micro
                for vr,loaded in evaluation_batches(store,cache,observed,va['row'].to_numpy(),infer_batch,mode,k):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        if mode=='F1':
                            z,valid,ok=loaded; z=torch.where(ok[...,None],z,model.day_mask); vp=model.head(model.across(z,valid)).squeeze(-1)
                        else: vp=model(*loaded)
                        predictions.append(vp.float().cpu().numpy())
        ic=daily_ic(va['day_id'].to_numpy(),np.concatenate(predictions),va['truth'].to_numpy())['ic'].drop_nulls().to_numpy()
        mean=float(np.mean(ic)); t=hac(ic); se=abs(mean/t) if abs(t)>1e-15 else float(np.std(ic)/np.sqrt(len(ic)))
        ex=validation_metrics(va,np.concatenate(predictions),store)
        validation.append(dict(epoch=epoch,ex_open_limit=ex,ic=mean,se=se,days=len(ic),hac6_t=t,train_seconds=train_seconds,validation_seconds=time.perf_counter()-infer_start)); print(job,validation[-1],flush=True)
        if mean>best: best=mean; patience=0; save(out/(job+'_best.pt'),model,opt,dict(epoch=epoch+1,offset=0,order=None),scheduler)
        else: patience+=1
        save(last,model,opt,dict(epoch=epoch+1,offset=0,order=None),scheduler,losses=losses,validation=validation,best=best,patience=patience,sampler_rng=rng.bit_generator.state)
        order=None; offset=0
        if patience>=2 or max_steps: break
    result=dict(random_labels=random_labels,validation=validation,loss_first=float(np.mean(losses[:20])),loss_last=float(np.mean(losses[-20:])),steps=len(losses),seconds=time.perf_counter()-wall_start)
    if random_labels: result['negative_control_pass']=abs(validation[-1]['ic'])<2*validation[-1]['se']
    write_json(out/(job+'.json'),result); attempt('completed',job,**result); return result

def throughput(store,out,steps=200):
    train=store.supervised('train')['row'].to_numpy(); result=[]
    for size,batch in [('1M',128),('10M',32)]:
        for read in ['first_pass','repeat_pass']:
            job=f'{out.name}_throughput_{size}_{read}'; attempt('started',job,steps=steps,batch=batch)
            seed(); model=L4(size).cuda(); opt=model.optimizer('F0'); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter()
            for i in range(steps):
                rows=train[(i*batch+np.arange(batch))%len(train)]
                x=store.batch(rows); opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(*x).float().square().mean()
                loss.backward(); opt.step()
            torch.cuda.synchronize(); sec=time.perf_counter()-t
            row=dict(size=size,read=read,steps=steps,batch=batch,seconds=sec,samples_per_second=steps*batch/sec,tokens_per_second=steps*batch*20*17/sec,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            result.append(row); attempt('completed',job,**row); print(json.dumps(row),flush=True)
            del model,opt,x,loss; torch.cuda.empty_cache(); budget()
    write_json(out/'throughput.json',result)

def main():
    a=argparse.ArgumentParser(); a.add_argument('stage',choices=['throughput','train','grid-job','pretrain-job']); a.add_argument('--out',required=True); a.add_argument('--steps',type=int,default=200)
    a.add_argument('--size',choices=CONFIGS,default='1M'); a.add_argument('--coverage',type=float,choices=[.25,.5,1.],default=1.)
    a.add_argument('--mode',choices=['F0','F1','F2'],default='F1'); a.add_argument('--epochs',type=int,default=8); a.add_argument('--pretrained',type=Path); z=a.parse_args()
    out=Path(z.out); out.mkdir(parents=True,exist_ok=True); seed(); store=Store()
    fit,_=store.split_pretrain(); norm=DATA/'normalization_2025.json'
    if norm.exists():
        obj=json.loads(norm.read_text()); store.mean=np.array(obj['mean'],np.float32); store.scale=np.array(obj['scale'],np.float32)
    else: store.fit_normalization(fit,norm)
    if z.stage=='throughput': throughput(store,out,z.steps)
    elif z.stage=='train':
        model=pretrain(store,out,z.steps); cache,observed=cache_daily(store,model,out)
        initial={k:v.clone() for k,v in model.state_dict().items()}
        finetune(store,model,out,cache,observed,epochs=1)
        model.load_state_dict(initial); finetune(store,model,out,cache,observed,random_labels=True,epochs=1)
    elif z.stage=='pretrain-job': pretrain(store,out,0,z.size,128 if z.size=='1M' else 64,z.coverage)
    else:
        if z.mode=='F0': seed(); model=L4(z.size).cuda()
        elif z.pretrained:
            seed(); model=L4(z.size).cuda(); model.load_state_dict(torch.load(z.pretrained,map_location='cpu',weights_only=False)['model'])
        else: model=pretrain(store,out,0,z.size,128 if z.size=='1M' else 64,z.coverage)
        cache,observed=cache_daily(store,model,out) if z.mode=='F1' else (None,None)
        finetune(store,model,out,cache,observed,mode=z.mode,epochs=z.epochs)

if __name__=='__main__': main()
