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
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def pretrain(store,out,steps=200,size='1M',batch=128,coverage=1.,patch_minutes=15,no_scale=False):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def cache_daily(store,model,out,batch=1024):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def cached_batch(store,cache,observed,rows,model,k=20):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def finetune(store,model,out,cache,observed,random_labels=False,epochs=1,max_steps=0,mode='F1',horizon=5,k=20,rank_loss=False,microbatch=None):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def throughput(store,out,steps=200):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def main():
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

if __name__=='__main__': main()
