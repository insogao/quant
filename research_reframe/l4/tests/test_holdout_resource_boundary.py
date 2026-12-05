from datetime import date
from types import SimpleNamespace
import numpy as np
import polars as pl
import pytest
from research_reframe.l4.access import public_scan,assert_public_dates
from research_reframe.l4.engineering_v2 import resources,data

def test_holdout_filtered_before_market_projection(tmp_path):
    path=tmp_path/'synthetic.parquet'
    pl.DataFrame({'date':[date(2026,9,30),date(2026,10,1),date(2026,11,2)],'value':[1.,9.,99.]}).write_parquet(path)
    result=public_scan(path).select('date','value').collect()
    assert result['value'].to_list()==[1.]
    assert_public_dates(result)
    with pytest.raises(ValueError): assert_public_dates(pl.DataFrame({'date':[date(2026,10,1)]}))

def test_tree_limit_and_worker_reduction(monkeypatch):
    monkeypatch.setattr(resources,'tree_memory',lambda:dict(tree_rss=12*2**30))
    with pytest.raises(MemoryError): resources.enforce_tree_limit()
    monkeypatch.setattr(resources,'tree_memory',lambda:dict(tree_rss=int(10.5*2**30)))
    monkeypatch.setattr(data,'available_memory',lambda:10*2**30)
    reader=data.Reader(SimpleNamespace(),workers=6)
    assert reader.desired_workers([dict(kind='day',rows=np.arange(1024))],0)==0
    monkeypatch.setattr(data,'available_memory',lambda:2*2**30)
    assert reader.desired_workers([dict(kind='day',rows=np.arange(1024))],0)==0

@pytest.mark.parametrize('fold',[2022,2024,2026])
def test_store_factory_uses_requested_fold_normalization(tmp_path,monkeypatch,fold):
    import json
    from research_reframe.l4 import grid_E
    (tmp_path/f'normalization_{fold}.json').write_text(json.dumps(dict(mean=[fold]*6,scale=[2]*6)))
    monkeypatch.setattr(grid_E,'DATA',tmp_path)
    monkeypatch.setattr(grid_E.pilot,'Store',lambda fold:SimpleNamespace(fold=fold))
    store=grid_E.get_store(fold)
    assert store.fold==fold and np.array_equal(store.mean,np.full(6,fold,dtype=np.float32))
