import numpy as np
from research_reframe.ranking_v2 import cross_rank,sample_rows

def test_cross_sectional_target_removes_daily_scale_and_is_bounded():
    day=np.array([0,0,0,1,1,1]);y=np.array([1.,2.,3.,-100.,0.,100.]);q=np.ones(6,bool)
    r=cross_rank(day,y,q)
    np.testing.assert_allclose(r,[-.5,0.,.5,-.5,0.,.5])
    changed=cross_rank(day,np.r_[y[:3],1e6*y[3:]],q)
    np.testing.assert_array_equal(r,changed)

def test_hash_training_sampling_is_capped_and_excludes_validation():
    day=np.repeat(np.arange(4),10);hashes=np.arange(40)[::-1].astype(np.uint64);mask=day<2
    idx=sample_rows(day,hashes,mask,cap=3)
    assert len(idx)==6 and (day[idx]<2).all()
    assert np.unique(day[idx],return_counts=True)[1].max()==3
    np.testing.assert_array_equal(idx,sample_rows(day,hashes,mask,cap=3))
