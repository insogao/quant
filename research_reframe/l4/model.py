import torch
from torch import nn
import torch.nn.functional as F
from contextlib import nullcontext

CONFIGS={'1M':(128,4,3,2),'10M':(256,8,6,6),'50M':(512,8,8,8)}

class Block(nn.Module):
    def __init__(self,d,heads,drop=.1):
        super().__init__(); self.heads=heads; self.drop=drop
        self.ln1=nn.LayerNorm(d); self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
        self.ln2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Dropout(drop),nn.Linear(4*d,d))
    def forward(self,x,valid):
        b,t,d=x.shape
        q,k,v=self.qkv(self.ln1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        if getattr(self,'fused_sdpa',False) and x.device.type=='cuda':
            from torch.nn.attention import sdpa_kernel,SDPBackend
            backend=sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION])
        else: backend=nullcontext()
        with backend: attn=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],dropout_p=self.drop if self.training else 0.)
        x=x+F.dropout(self.proj(attn.transpose(1,2).reshape(b,t,d)),self.drop,self.training)
        return x+F.dropout(self.ff(self.ln2(x)),self.drop,self.training)

class L4(nn.Module):
    def __init__(self,size='1M',drop=.1,patch_minutes=15,no_scale=False):
        super().__init__(); d,heads,li,lc=CONFIGS[size]; self.size=size; self.d=d
        self.patch_minutes=patch_minutes; self.no_scale=no_scale; self.token_count=1+240//patch_minutes
        self.inp=nn.Linear(patch_minutes*8,d); self.position=nn.Parameter(torch.zeros(self.token_count,d))
        self.session=nn.Embedding(3,d); self.day_position=nn.Parameter(torch.zeros(60,d))
        self.register_buffer('_session_ids',torch.tensor([0]+[1]*(120//patch_minutes)+[2]*(120//patch_minutes)),persistent=False)
        self.patch_mask=nn.Parameter(torch.zeros(d)); self.day_mask=nn.Parameter(torch.zeros(d))
        self.board=nn.Embedding(5,d); self.meta=nn.Linear(3,d)
        self.intra=nn.ModuleList([Block(d,heads,drop) for _ in range(li)]); self.intra_norm=nn.LayerNorm(d)
        self.cross=nn.ModuleList([Block(d,heads,drop) for _ in range(lc)]); self.cross_norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,1); self.reconstruct=nn.Linear(d,patch_minutes*8)
    def patches(self,x,mask):
        if self.patch_minutes==15 or x.shape[-3]==49: return x,mask
        auction=x[...,0:1,:5,:]; auction_mask=mask[...,0:1,:5,:]
        rest=x[...,1:,:,:].reshape(*x.shape[:-3],48,5,8)
        rest_mask=mask[...,1:,:,:].reshape(*mask.shape[:-3],48,5,6)
        return torch.cat([auction,rest],-3),torch.cat([auction_mask,rest_mask],-3)
    def daily(self,x,mask,meta,board,hidden=None,states=False):
        x,mask=self.patches(x,mask)
        if self.no_scale:
            meta=meta.clone(); meta[...,0]=0
        valid=mask.any(-1).any(-1) # [B,17]
        observed=valid.any(-1); safe=valid.clone(); safe[:,0] |= ~observed
        h=self.inp(x.flatten(-2))
        if hidden is not None: h=torch.where(hidden[...,None],self.patch_mask,h)
        h=h+self.position+self.session(self._session_ids)
        for layer in self.intra: h=layer(h,safe)
        h=self.intra_norm(h)
        z=(h*valid[...,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None]
        z=torch.where(observed[:,None],z,self.day_mask)
        z=z+self.meta(meta)+self.board(board)
        return (z,h,observed) if states else (z,observed)
    def across(self,z,valid):
        safe=valid.clone(); safe[:,-1]=True
        z=z+self.day_position[-z.shape[1]:]
        for layer in self.cross: z=layer(z,safe)
        return self.cross_norm(z[:,-1])
    def forward(self,x,mask,meta,board):
        b,k=x.shape[:2]
        z,valid=self.daily(x.flatten(0,1),mask.flatten(0,1),meta.flatten(0,1),board.flatten(0,1))
        return self.head(self.across(z.reshape(b,k,-1),valid.reshape(b,k))).squeeze(-1)
    def configure(self,mode):
        if mode not in ['F0','F1','F2']: raise ValueError(mode)
        for p in self.parameters(): p.requires_grad_(True)
        if mode=='F1':
            names=['inp','position','session','patch_mask','day_mask','board','meta','intra','intra_norm']
            for name,p in self.named_parameters():
                if name.split('.')[0] in names: p.requires_grad_(False)
        return self
    def optimizer(self,mode,fused=True):
        self.configure(mode)
        parameters=[p for p in self.parameters() if p.requires_grad]
        if fused and parameters and parameters[0].device.type=='cuda':
            try: return torch.optim.AdamW(parameters,lr=3e-4,weight_decay=.01,fused=True)
            except (RuntimeError,TypeError,NotImplementedError): pass
        return torch.optim.AdamW(parameters,lr=3e-4,weight_decay=.01,foreach=True)

def masked_mse(pred,target,mask):
    return ((pred.float()-target.float()).square()*mask).sum()/mask.sum().clamp_min(1)

def intra_loss(model,x,mask,meta,board):
    x,mask=model.patches(x,mask)
    valid=mask.any(-1).any(-1)
    hidden=(torch.rand(valid.shape,device=x.device)<.4)&valid
    _,h,_=model.daily(x,mask,meta,board,hidden=hidden,states=True)
    pred=model.reconstruct(h).reshape_as(x)
    return masked_mse(pred[...,:6],x[...,:6],mask&hidden[:,:,None,None])

def strict_past_context(model,z,observed,target_day):
    """v1 right-aligned history before d, followed by a masked query day."""
    b,k=z.shape[:2]; device=z.device
    source=target_day[:,None]+torch.arange(k-1,device=device)[None,:]-(k-1)
    batch=torch.arange(b,device=device)[:,None]; past=source>=0
    history=z[batch,source.clamp_min(0)]
    valid=observed[batch,source.clamp_min(0)]&past
    h=torch.cat((torch.where(past[...,None],history,model.day_mask),model.day_mask.expand(b,1,-1)),1)
    return h,torch.cat((valid,torch.ones(b,1,dtype=torch.bool,device=device)),1)

def cross_loss(model,x,mask,meta,board):
    # Independent target day/patch per window. Right-align its strict past;
    # future days and the hidden target never enter the daily encoder.
    x,mask=model.patches(x,mask)
    b,k=x.shape[:2]; device=x.device
    target_day=torch.randint(1,k,(b,),device=device)
    patch=torch.randint(1,model.token_count,(b,),device=device)
    source=target_day[:,None]+torch.arange(k-1,device=device)[None,:]-(k-1)
    past=source>=0; batch=torch.arange(b,device=device)[:,None].expand_as(source)
    bi=batch[past]; di=source[past]
    encoded,observed=model.daily(x[bi,di],mask[bi,di],meta[bi,di],board[bi,di])
    z=model.day_mask.expand(b,k,-1).clone(); z[:,:-1][past]=encoded
    valid=torch.zeros(b,k,dtype=torch.bool,device=device); valid[:,:-1][past]=observed; valid[:,-1]=True
    if hasattr(model,'cross_query'):
        z=model.day_mask.expand(b,k,-1).clone(); z[bi,di]=encoded
        valid=torch.zeros(b,k,dtype=torch.bool,device=device); valid[bi,di]=observed
        pred=model.cross_query(z,valid,patch,target_day)
    else: pred=model.reconstruct(model.across(z,valid))
    pred=pred.reshape(b,model.patch_minutes,8)
    row=torch.arange(b,device=device)
    return masked_mse(pred[...,:6],x[row,target_day,patch,:,:6],mask[row,target_day,patch])

if __name__=='__main__':
    import json
    print(json.dumps({s:{'total':sum(p.numel() for p in L4(s).parameters()),'block':12*c[0]**2+13*c[0]} for s,c in CONFIGS.items()},indent=2))
