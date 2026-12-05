import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch
from .common import DATA, OUT, write_json, budget,sha256
from ..benchmark import split_masks
from .access import public_scan,assert_public_dates

class Store:
    def __init__(self,path=DATA/'store',fold=2025):
        path=Path(path); self.fold=fold; self.path=path
        if (path/'manifest.json').exists():
            manifest=json.loads((path/'manifest.json').read_text())
            if manifest.get('index_sha256')!=sha256(path/'index.parquet'): raise ValueError('Panel-aligned store index digest mismatch')
        self.index=public_scan(path/'index.parquet').collect(); n=len(self.index)
        if 'manifest' in locals() and n!=manifest['rows']: raise ValueError('Store contains sealed rows; refusing this store version')
        self.token_path=path/'tokens.f32'
        if self.token_path.exists(): self.token_dtype='float32'
        else: self.token_path=DATA/'engineering_v2/store16/tokens.f16'; self.token_dtype='float16'
        self.x=np.memmap(self.token_path,dtype=self.token_dtype,mode='r',shape=(n,17,15,8))
        self.mask=np.memmap(path/'masks.u8',dtype='uint8',mode='r',shape=(n,17,15))
        symbols=self.index['symbol'].unique().sort().to_list(); self.symbols=symbols
        self.sid=self.index['symbol'].replace_strict({s:i for i,s in enumerate(symbols)},return_dtype=pl.Int32).to_numpy()
        self.days=self.index['day_id'].to_numpy(); self.lookup=np.full((len(symbols),int(self.days.max())+1),-1,np.int32)
        self.lookup[self.sid,self.days]=np.arange(n,dtype=np.int32)
        self.metadata=np.column_stack([np.log1p(self.index['adv'].fill_null(0).to_numpy()),self.index['adv'].is_not_null().to_numpy(),self.index['action'].to_numpy()]).astype(np.float32)
        self.boards=np.array([4 if 'XBSE' in s else 3 if s.startswith(('688','689')) else 2 if s.startswith(('300','301')) else 1 if 'XSHG' in s else 0 for s in symbols],np.int64)
        self.mean=np.zeros(6,np.float32); self.scale=np.ones(6,np.float32)
    def remap(self):
        self.x._mmap.close(); self.mask._mmap.close(); n=len(self.index)
        self.x=np.memmap(getattr(self,'token_path',self.path/'tokens.f32'),dtype=getattr(self,'token_dtype','float32'),mode='r',shape=(n,17,15,8))
        self.mask=np.memmap(self.path/'masks.u8',dtype='uint8',mode='r',shape=(n,17,15))
    def windows(self,rows,k=20):
        days=self.days[rows,None]+np.arange(1-k,1)
        result=self.lookup[self.sid[rows,None],days.clip(0,self.lookup.shape[1]-1)]
        return np.where(days>=0,result,-1)
    def batch(self,rows,device='cuda',window=True,k=20):
        ids=self.windows(np.asarray(rows),k) if window else np.asarray(rows)
        ok=ids>=0; take=ids.clip(0)
        x=np.array(self.x[take],dtype=np.float32); packed=np.array(self.mask[take]); mask=(packed[...,None]&(1<<np.arange(6,dtype=np.uint8)))!=0
        mask &= ok[...,None,None,None]
        x[...,:6]=np.where(mask,(x[...,:6]-self.mean)/self.scale,0)
        x[...,6:]*=ok[...,None,None,None]
        meta=np.where(ok[...,None],self.metadata[take],0)
        own_board=self.boards[self.sid[np.asarray(rows)]]
        board=np.broadcast_to(own_board[:,None],ids.shape).copy() if window else own_board
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (x,mask,meta,board))
    def split_pretrain(self,year=None):
        year=year if year is not None else getattr(self,'fold',2025)
        keys=public_scan(OUT/'data/panel.parquet').select('symbol','date','day_id','label_end').collect()
        tr,_,_=split_masks(keys,year)
        allowed=np.unique(keys['day_id'].to_numpy()[tr]); boundary=allowed[int(len(allowed)*.9)]
        fit=np.flatnonzero(self.days<boundary-6); valid=np.flatnonzero((self.days>=boundary+6)&(self.days<=allowed.max()))
        return fit,valid
    def endpoints(self,rows):
        # One deterministic endpoint per symbol per five-session block.
        selected=[]
        for group in np.split(np.asarray(rows),np.flatnonzero(np.diff(self.sid[rows]*10000+self.days[rows]//5))+1):
            if len(group):
                key=f'{self.symbols[self.sid[group[0]]]}:{self.days[group[0]]//5}'
                selected.append(group[int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')%len(group)])
        return np.asarray(selected,dtype=np.int64)
    def fit_normalization(self,rows,path):
        count=np.zeros(6,np.float64); total=count.copy(); squares=count.copy()
        for start in range(0,len(rows),2048):
            ids=rows[start:start+2048]; x=np.asarray(self.x[ids,...,:6],dtype=np.float64)
            m=(self.mask[ids,...,None]&(1<<np.arange(6,dtype=np.uint8)))!=0
            count+=m.sum((0,1,2)); total+=(x*m).sum((0,1,2)); squares+=(x*x*m).sum((0,1,2))
            budget()
            if start%(2048*50)==0: self.remap()
        self.mean=(total/count.clip(1)).astype(np.float32)
        self.scale=np.sqrt(np.maximum(squares/count.clip(1)-self.mean.astype(float)**2,0)).astype(np.float32); self.scale[self.scale==0]=1
        write_json(path,dict(mean=self.mean.tolist(),scale=self.scale.tolist(),count=count.tolist(),last_day=int(self.days[rows].max())))
    def supervised(self,split,h=5,year=None):
        year=year if year is not None else getattr(self,'fold',2025)
        if split not in ['train','valid']: raise ValueError('Test target access is prohibited in stages A-D')
        keys=pl.read_parquet(DATA/f'protocol/{year}_H{h}_{split}.parquet')
        assert_public_dates(keys)
        # Explicit predicate before target projection; never read 2025+ target values.
        label=(public_scan(OUT/'data/panel.parquet').filter(pl.col('date').dt.year()<year)
            .select('symbol','date',pl.col(f'hold_resid{h}').alias('truth'),'bars','amount').collect())
        from ..ranking_v2 import cross_rank
        rank=cross_rank(label['date'].cast(pl.Int32).to_numpy(),label['truth'].to_numpy(),(label['bars'].to_numpy()>=200)&(label['amount'].to_numpy()>0))
        label=label.with_columns(pl.Series('target',rank)).select('symbol','date','truth','target')
        q=keys.join(self.index.select('symbol','date','row'),on=['symbol','date'],how='left',maintain_order='left').join(label,on=['symbol','date'],how='left',maintain_order='left')
        assert q['row'].null_count()==0 and q['truth'].is_finite().all()
        return q
