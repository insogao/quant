"""Canonical engineering configuration, independent of research selection."""
from dataclasses import dataclass,asdict
import hashlib,json

@dataclass(frozen=True)
class Config:
    size:str='1M'
    fold:int=2025
    seed:int=20261128
    logical_batch:int=1024
    day_micro:int=1024
    block_days:int=8
    workers:int=2
    prefetch_factor:int=1
    dtype:str='float32'
    patch_minutes:int=15
    protocol:str='v1.2-query-token-global-reduction'
    engineering:str='engineering_v2'
    power_mode:str='unspecified'
    def canonical(self): return json.dumps(asdict(self),sort_keys=True,separators=(',',':'))
    def digest(self): return hashlib.sha256(self.canonical().encode()).hexdigest()

@dataclass(frozen=True)
class TrialConfig(Config):
    kind:str='fine'
    mode:str='F1'
    horizon:int=5
    coverage:float=1.
    no_scale:bool=False
    window:int=20
    rank_loss:bool=False
    random_frozen:bool=False
    epochs:int=8
    patience:int=2
    scope:str='grid_E'
    random_labels:bool=False
    def validate_research(self):
        if self.scope=='stage_F':
            if self.fold not in [2024,2025] or self.horizon!=5 or self.size not in ['1M','10M']: raise ValueError('Stage F scope exceeded')
        else:
            if self.fold!=2025 or self.horizon!=5: raise ValueError('Current selection authorization is 2025 fold / H5 only')
            if self.size!='1M': raise ValueError('10M research grid is not authorized')
        if self.logical_batch!=1024: raise ValueError('All research cells require logical batch 1024')
        if self.window not in [20,60] or (self.window==60 and self.mode!='F1'): raise ValueError('K60 requires frozen daily encoder F1')
        if self.rank_loss and self.mode!='F1': raise ValueError('Registered rank ablation uses F1')
