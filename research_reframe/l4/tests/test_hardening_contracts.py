from dataclasses import replace
from types import SimpleNamespace
import datetime,json
import numpy as np
import polars as pl
import pytest
import torch
from research_reframe.l4.common import sha256
from research_reframe.l4.engineering_v2.config import TrialConfig
from research_reframe.l4.engineering_v2.identity import RunManifest,bind,daily_weights_sha256
from research_reframe.l4.engineering_v2.selection import coverage
from research_reframe.l4.engineering_v2.job_specs import jobs
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.cache import validate
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture
from research_reframe.l4.fast_inference import DailyCache

def test_registered_queue_controls_and_equal_logical_batches():
    q=jobs(); assert len(q)==27 and len([x for x in q if x['config'].kind=='fine'])==20
    assert any(x['config'].random_frozen and x['config'].mode=='F1' for x in q)
    assert all(x['config'].logical_batch==1024 and x['config'].size=='1M' for x in q)
    patch=[x for x in q if x['config'].patch_minutes==5]
    assert len(patch)==2 and any(x['config'].kind=='pretrain' and x['config'].epochs==3 for x in patch)
    with pytest.raises(ValueError): replace(TrialConfig(),size='10M').validate_research()
    with pytest.raises(ValueError): replace(TrialConfig(),mode='F2',window=60).validate_research()

def test_research_approval_gate_before_any_work(tmp_path):
    from research_reframe.l4.engineering_v2.trials import require_review
    with pytest.raises(PermissionError,match='approval is absent'): require_review(tmp_path/'missing.json')

def test_nested_board_stratified_coverage():
    symbols=[f's{i}' for i in range(20)]; s=SimpleNamespace(symbols=symbols,sid=np.repeat(np.arange(20),2),boards=np.repeat(np.arange(5),4))
    s.endpoints=lambda rows:rows[::2]
    fit=np.arange(40); a=coverage(s,fit,.25); b=coverage(s,fit,.5); c=coverage(s,fit,1.)
    assert set(a[0])<set(b[0])<set(c[0])
    assert all(v['selected']==1 for v in a[2]['boards'].values()) and all(v['selected']==2 for v in b[2]['boards'].values())

def test_cached_lookup_never_borrows_row_zero(tmp_path):
    store,data=dataset_fixture(tmp_path); folder=tmp_path/'cache'; folder.mkdir()
    np.save(folder/'z.npy',np.ones((8,128),np.float32)); np.save(folder/'observed.npy',np.ones(8,bool)); lookup=np.arange(8,dtype=np.int32); lookup[3]=-1; np.save(folder/'lookup.npy',lookup)
    manifest=RunManifest({'version':'v1.1','seed':1}); bind(folder/'identity.json',manifest)
    with pytest.raises(AssertionError,match='absent'): data.read_cache(np.array([3]),folder,2,manifest.digest())
    with pytest.raises(ValueError,match='identity mismatch'): data.read_cache(np.array([2]),folder,2,'wrong')
    # The GPU cache validates the CPU row mapping before any CUDA operation.
    cache=object.__new__(DailyCache); cache.store=store; cache.model=EngineeringL4(drop=0).eval(); cache.k=2; cache.lookup_cpu=lookup; cache.capture_identity()
    with pytest.raises(ValueError,match='absent'): cache.windows(np.array([3]))

def test_cache_encoder_normalizer_and_content_identity(tmp_path):
    store,data=dataset_fixture(tmp_path); model=EngineeringL4(drop=0).eval(); manifest=RunManifest({'seed':1})
    folder=tmp_path/'bound'; folder.mkdir()
    for name,value in [('z.npy',np.ones((8,128),np.float32)),('lookup.npy',np.arange(8,dtype=np.int32)),('observed.npy',np.ones(8,bool))]: np.save(folder/name,value)
    bind(folder/'identity.json',manifest,daily_weights_sha256=daily_weights_sha256(model),files={p.name:sha256(p) for p in folder.glob('*.npy')})
    validate(folder,manifest,model)
    with torch.no_grad(): model.inp.weight.add_(.01)
    with pytest.raises(ValueError,match='encoder weights'): validate(folder,manifest,model)
    cache=object.__new__(DailyCache); cache.store=store; cache.model=model; cache.capture_identity()
    store.mean=store.mean+.1
    with pytest.raises(ValueError,match='Normalization'): cache.assert_frozen()

def test_daily_metrics_committed_once_all_ex_and_paired(tmp_path,monkeypatch):
    import research_reframe.l4.engineering_v2.metrics as metrics
    from research_reframe.ranking_v2 import daily_ic
    dates=[datetime.date(2024,1,2)+datetime.timedelta(days=i) for i in range(4)]
    days=np.repeat(np.arange(4),4); truth=np.tile([1.,3.,2.,4.],4); pred=truth.copy(); baseline=-truth
    va=pl.DataFrame(dict(symbol=[f's{i}' for i in range(4)]*4,date=[d for d in dates for _ in range(4)],day_id=days,truth=truth))
    folder=tmp_path/'l3'; folder.mkdir(); daily_ic(days,baseline,truth).write_parquet(folder/'H5_daily_validation_ic.parquet')
    va.select('symbol','date').with_columns(pl.Series('prediction',baseline)).write_parquet(folder/'H5_validation_predictions.parquet')
    mask=np.tile([True,True,True,False],4); monkeypatch.setattr(metrics,'execution_eligibility',lambda *args:mask)
    manifest=RunManifest({'test':'daily metrics'}); scorer=metrics.ValidationScorer(None,va,tmp_path/'out',manifest,folder)
    first=scorer(0,pred); again=scorer(0,-pred)
    assert first==again and first['all']['ic']==1 and first['ex_open_limit']['rows']==12
    assert first['all']['delta_ic']==2 and first['all']['paired_hac6_t']>0
    frames=pl.read_parquet(first['daily_file']); assert set(frames['scope'])=={'all','ex_open_limit'}

def test_index_arrays_are_atomic_and_bound_to_source(tmp_path):
    from research_reframe.l4.engineering_v2.data import prepare_arrays
    store,data=dataset_fixture(tmp_path); store.index.write_parquet(store.path/'index.parquet'); target=tmp_path/'bound_arrays'
    digest=prepare_arrays(store,target); assert digest==prepare_arrays(store,target)
    np.save(target/'sid.npy',np.zeros(8,np.int32))
    with pytest.raises(ValueError,match='panel-aligned'): prepare_arrays(store,target)
