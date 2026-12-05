"""Bounded one-logical-batch staging; draws and valid-element denominators."""
import torch

def prepare(model,requests,items,device):
    counts=[len(i['extra']['core']) for i in items]; ends=[len(i['extra']['windows']) for i in items]
    hidden=(torch.rand((sum(counts),model.token_count),device=device)<.4).cpu()
    d=torch.randint(1,20,(sum(ends),),device=device).cpu()
    patch=torch.randint(1,model.token_count,(sum(ends),),device=device).cpu()
    offset=end_offset=0; intra_count=cross_count=0
    for req,item,n,m in zip(requests,items,counts,ends):
        x,mask,_,_=item['value']; x,mask=model.patches(x,mask); e=dict(item['extra'])
        h=hidden[offset:offset+n]&mask[e['core']].any(-1).any(-1)
        intra_count+=(mask[e['core']]&h[:,:,None,None]).sum()
        target_d=d[end_offset:end_offset+m]; p=patch[end_offset:end_offset+m]
        if m:
            target_rows=e['windows'][torch.arange(m),target_d]; present=target_rows>=0
            cross_count+=(mask[target_rows.clamp_min(0),p]&present[:,None,None]).sum()
        e.update(ssl_hidden=h,ssl_target_day=target_d,ssl_patch=p); item['extra']=e
        offset+=n; end_offset+=m
    den=torch.tensor([intra_count,cross_count],dtype=torch.float32).clamp_min(1)
    for item in items:
        item['extra']['ssl_denominators']=den
        if device.type=='cuda': item['extra']={k:v.pin_memory() if not v.is_pinned() else v for k,v in item['extra'].items()}

def items(model,reader,requests,start=0):
    source=iter(reader.iter(requests,start)); cursor=start
    while cursor<len(requests):
        req=requests[cursor]
        if req['objective']!='pre': yield next(source); cursor+=1; continue
        end=cursor+1
        while not requests[end-1]['last']: end+=1
        batch=[next(source) for _ in range(cursor,end)]
        prepare(model,requests[cursor:end],batch,next(model.parameters()).device)
        yield from batch
        cursor=end
