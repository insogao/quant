from ..model import L4
import torch
import os

class EngineeringL4(L4):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for block in [*self.intra,*self.cross]: block.fused_sdpa=True
        self.target_patch=torch.nn.Embedding(self.token_count,self.d)
    def decode_patch(self,h,patch):
        raise RuntimeError('v1.2 requires patch conditioning before cross attention; use cross_query')
    def cross_query(self,z,seen,patch,target_day=None):
        b,k=z.shape[:2]; rows=torch.arange(b,device=z.device)
        target_day=torch.full((b,),k-1,device=z.device,dtype=torch.long) if target_day is None else target_day
        past=torch.arange(k,device=z.device)[None,:]<target_day[:,None]
        z=torch.where(past[...,None],z,self.day_mask)
        query=self.day_mask+self.target_patch(patch)+self.session(self._session_ids[patch])
        z=z.clone(); z[rows,target_day]=query
        valid=seen&past; valid[rows,target_day]=True
        z=z+self.day_position[-k:]
        for block in self.cross: z=block(z,valid)
        return self.reconstruct(self.cross_norm(z[rows,target_day]))
    def optimizer(self,mode,fused=True):
        return super().optimizer(mode,fused=fused)
    def shared_windows(self,z,observed,windows):
        if os.environ.get('L4_INDEX_ASSERT')=='1':
            # Synchronizing device assertions are diagnostic-only; no RNG draws.
            if windows.dtype!=torch.long or observed.shape[0]!=z.shape[0]: raise ValueError('Shared-window shape/dtype mismatch')
            if not bool(((windows>=-1)&(windows<z.shape[0])).all().item()): raise IndexError('Shared-window index outside encoded-day tensor')
        valid=windows>=0; index=windows.clamp_min(0).flatten()
        h=z.index_select(0,index).reshape(*windows.shape,self.d)
        seen=observed.index_select(0,index).reshape_as(windows)&valid
        return torch.where(valid[...,None],h,self.day_mask),seen
    def shared_predict(self,z,observed,windows):
        h,seen=self.shared_windows(z,observed,windows)
        return self.head(self.across(h,seen)).squeeze(-1)
    def shared_cross(self,z,observed,windows,patch,target_day):
        h,seen=self.shared_windows(z,observed,windows)
        # Preserve v1's random d and right-aligned strict past. Target d and
        # later days have no path into the bidirectional cross encoder.
        return self.cross_query(h,seen,patch,target_day)
