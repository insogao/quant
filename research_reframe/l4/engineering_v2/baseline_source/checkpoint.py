import os
import random
import time
from pathlib import Path
import numpy as np
import torch

def save(path,model,optimizer,cursor,scheduler=None,**extra):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),cursor=cursor,
        scheduler=scheduler.state_dict() if scheduler else None,
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,**extra)
    temp=path.with_name(path.name+'.atomic')
    with temp.open('wb') as f: torch.save(state,f); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def load(path,model,optimizer,scheduler=None):
    state=torch.load(path,weights_only=False,map_location='cpu'); model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
    if scheduler and state['scheduler']: scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state

class Periodic:
    def __init__(self,seconds=1200): self.seconds=seconds; self.last=time.monotonic()
    def due(self):
        if time.monotonic()-self.last>=self.seconds: self.last=time.monotonic(); return True
        return False
