import copy
import numpy as np
import torch
from research_reframe.l4.engineering_v2.cache import shared_identity
from research_reframe.l4.engineering_v2.identity import RunManifest
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture

def test_shared_encoder_key_independent_of_job_head_and_window():
    model=EngineeringL4(drop=0).eval()
    base=dict(config=dict(fold=2025,window=20),data=dict(index_sha256='index',normalization_sha256='norm'),content_identity=dict(files={'fake/tokens.f16':'tokens','fake/masks.u8':'mask'}))
    a=shared_identity(model,RunManifest(base)).digest()
    changed=copy.deepcopy(base); changed['config'].update(window=60,rank_loss=True,job='another')
    with torch.no_grad(): model.head.weight.add_(1)
    assert shared_identity(model,RunManifest(changed)).digest()==a
    changed['data']['normalization_sha256']='different'
    assert shared_identity(model,RunManifest(changed)).digest()!=a
    with torch.no_grad(): model.inp.weight.add_(1)
    assert shared_identity(model,RunManifest(base)).digest()!=a

def test_f16_cache_read_restores_float32(tmp_path):
    store,dataset=dataset_fixture(tmp_path); path=tmp_path/'cache'; path.mkdir()
    z=(np.arange(8*128).reshape(8,128)/7).astype(np.float16)
    for name,value in [('z',z),('lookup',np.arange(8,dtype=np.int32)),('observed',np.ones(8,bool))]: np.save(path/(name+'.npy'),value)
    rows=np.array([2,7]); actual,_,_=dataset.read_cache(rows,path,3)
    assert actual.dtype==torch.float32
    np.testing.assert_array_equal(actual.numpy(),z[store.windows(rows,3)].astype(np.float32))
