"""Main-process deterministic stock blocks; workers never draw random numbers."""
import numpy as np

def block_order(store,rows,seed,block_days=32):
    rows=np.asarray(rows,np.int64)
    order=np.lexsort((store.days[rows],store.sid[rows])); rows=rows[order]
    stocks=np.split(rows,np.flatnonzero(np.diff(store.sid[rows]))+1)
    groups=[stock[i:i+block_days] for stock in stocks for i in range(0,len(stock),block_days)]
    rng=np.random.default_rng(seed)
    return np.concatenate([groups[i] for i in rng.permutation(len(groups))])

def request(store,core,kind,endpoint_set=None,target=None):
    core=np.asarray(core,np.int64)
    ends=core if kind=='fine' else core[endpoint_set[core]]
    w=store.windows(ends,20)
    unique=np.union1d(core,w[w>=0])
    local=np.searchsorted(unique,w.clip(0)); local=np.where(w>=0,local,-1)
    # Missing dates cannot borrow another observed day.
    assert np.array_equal(unique[local[w>=0]],w[w>=0])
    item=dict(kind='shared',rows=unique,windows=local.astype(np.int64),core=np.searchsorted(unique,core).astype(np.int64),ends=np.searchsorted(unique,ends).astype(np.int64),count=len(core))
    if target is not None: item['target']=np.asarray(target,np.float32)
    return item

def make_requests(store,rows,config,kind,endpoint_set=None,targets=None,shuffle=True):
    rows=np.asarray(rows,np.int64)
    if endpoint_set is not None and np.asarray(endpoint_set).dtype!=bool:
        flags=np.zeros(len(store.index),bool); flags[endpoint_set]=True; endpoint_set=flags
    if shuffle:
        ordered=block_order(store,rows,config.seed,config.block_days)
        if targets is not None:
            mapping=np.full(len(store.index),-1,np.int32); mapping[rows]=np.arange(len(rows)); targets=targets[mapping[ordered]]
        rows=ordered
    result=[]
    for logical,start in enumerate(range(0,len(rows),config.logical_batch)):
        group=rows[start:start+config.logical_batch]; current=0; first=len(result)
        while current<len(group):
            # Binary search a maximal microbatch bounded by UNIQUE encoded days.
            low=current+1; high=len(group); best=None
            while low<=high:
                end=(low+high)//2
                item=request(store,group[current:end],kind,endpoint_set,None if targets is None else targets[start+current:start+end])
                if len(item['rows'])<=config.day_micro or end==current+1:
                    best=(end,item); low=end+1
                else: high=end-1
            end,item=best; item.update(logical=logical,total=len(group),last=end==len(group),objective=kind)
            result.append(item); current=end
        cross_total=sum(len(r['ends']) for r in result[first:])
        for item in result[first:]: item['cross_total']=cross_total
    assert sum(r['count'] for r in result)==len(rows)
    return result

def ssl_validation_requests(store,held,config):
    held=np.asarray(held); floor=int(store.days[held].min()); ceiling=int(store.days[held].max())
    ends=store.endpoints(held); ends=ends[store.days[ends]>=floor+19]
    for i in range(0,len(ends),4096):
        w=store.windows(ends[i:i+4096],20); valid=w[w>=0]
        if not np.all((store.days[valid]>=floor)&(store.days[valid]<=ceiling)&np.isin(valid,held)):
            raise ValueError('SSL validation context or potential target is outside held segment')
    return make_requests(store,held,config,'pre',endpoint_set=ends,shuffle=False)

def composition(store,requests):
    records=[]; groups={}
    for req in requests:
        rows=req['rows'][req['core']] if req['kind']=='shared' else req['rows']
        groups.setdefault(req['logical'],[]).append(rows)
    for logical,parts in groups.items():
        rows=np.concatenate(parts); records.append(dict(logical=logical,samples=len(rows),stocks=len(np.unique(store.sid[rows])),dates=len(np.unique(store.days[rows]))))
    return records
