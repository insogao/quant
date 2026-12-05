"""Frozen SSL validation, retaining original mask draws and reduction groups."""
import numpy as np
import torch
from contextlib import nullcontext
from ..model import masked_mse
from .data import Reader,to_device
from .inference import DailyCache

def evaluate(store,model,valid,endpoints,dataset,logical_batch=1024,workers=6,reader=None):
    endpoints=np.asarray(endpoints); endpoints=endpoints[store.days[endpoints]>=store.days[valid].min()+19]
    if reader is None:
        with Reader(dataset,workers=workers,prefetch_factor=1) as active:
            return evaluate(store,model,valid,endpoints,dataset,logical_batch,workers,active)
    was_training=model.training; model.eval(); device='cuda'; width=max(1,logical_batch//5)
    # Draw in exactly the old call order. Workers only receive deterministic IDs.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
        torch.manual_seed(20261128+25)
        hidden=[]
        for i in range(0,len(valid),logical_batch): hidden.append(torch.rand((len(valid[i:i+logical_batch]),model.token_count),device=device)<.4)
        targets=[]; patches=[]
        for i in range(0,len(endpoints),width):
            n=len(endpoints[i:i+width]); targets.append(torch.randint(1,20,(n,),device=device)); patches.append(torch.randint(1,model.token_count,(n,),device=device))
        all_hidden=torch.cat(hidden); target=torch.cat(targets); patch=torch.cat(patches)
        physical=4096 if model.d==128 else 2048
        intra_num=[]; intra_den=[]; cross_num=[]; cross_den=[]
        with nullcontext(reader):
            requests=[dict(kind='day',rows=valid[i:i+physical]) for i in range(0,len(valid),physical)]
            offset=0
            for item in reader.iter(requests):
                x,mask,meta,board=to_device(item); x,mask=model.patches(x,mask); n=len(x)
                selected=all_hidden[offset:offset+n]&mask.any(-1).any(-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    _,h,_=model.daily(x,mask,meta,board,hidden=selected,states=True); pred=model.reconstruct(h).reshape_as(x)
                active=mask&selected[:,:,None,None]
                intra_num.append(((pred[...,:6].float()-x[...,:6]).square()*active).sum((1,2,3)).cpu().numpy()); intra_den.append(active.sum((1,2,3)).cpu().numpy()); offset+=n
        cache=DailyCache(store,model,endpoints,dataset,workers=workers,reader=reader)
        raw_windows=store.windows(endpoints); target_rows=raw_windows[np.arange(len(endpoints)),target.cpu().numpy()]
        requests=[dict(kind='day',rows=target_rows[i:i+physical]) for i in range(0,len(target_rows),physical)]
        with nullcontext(reader):
            offset=0
            for item in reader.iter(requests):
                x,mask,_,_=to_device(item); x,mask=model.patches(x,mask); n=len(x)
                t=target[offset:offset+n]; p=patch[offset:offset+n]; rows=endpoints[offset:offset+n]
                z,obs=cache.windows(rows); original=z; source=t[:,None]+torch.arange(19,device=device)[None,:]-19; bi=torch.arange(n,device=device)[:,None]
                history=z[bi,source.clamp_min(0)]; observed=obs[bi,source.clamp_min(0)]&(source>=0)
                z=model.day_mask.expand(n,20,-1).clone(); z[:,:-1]=torch.where((source>=0)[...,None],history,model.day_mask)
                observed=torch.cat([observed,torch.ones(n,1,dtype=torch.bool,device=device)],1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=(model.cross_query(original,obs,p,t) if hasattr(model,'cross_query') else model.reconstruct(model.across(z,observed))).reshape(n,model.patch_minutes,8)
                index=torch.arange(n,device=device); active=mask[index,p]
                cross_num.append(((pred[...,:6].float()-x[index,p,:,:6]).square()*active).sum((1,2)).cpu().numpy()); cross_den.append(active.sum((1,2)).cpu().numpy()); offset+=n
        def original_groups(nums,dens,size):
            nums=np.concatenate(nums); dens=np.concatenate(dens); total=0.
            for i in range(0,len(nums),size):
                n=len(nums[i:i+size]); total+=float(nums[i:i+size].sum(dtype=np.float64)/max(1,dens[i:i+size].sum()))*n
            return total/len(nums)
        loss=original_groups(intra_num,intra_den,logical_batch)+original_groups(cross_num,cross_den,width)
    model.train(was_training); return loss
