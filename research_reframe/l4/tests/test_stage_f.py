import numpy as np
import pytest
from dataclasses import replace
from research_reframe.l4.engineering_v2.stage_f import specs
from research_reframe.l4.engineering_v2.stage_f_report import daily_rank

def test_stage_f_authorized_shapes_and_negative_gate_scope():
    stages=specs(); assert [len(q) for q in stages.values()]==[1,5,7]
    assert stages['F1'][0]['config'].random_labels
    for stage,q in stages.items():
        for spec in q:
            cfg=spec['config'];cfg.validate_research()
            assert cfg.dtype=='float16' and cfg.block_days==8
            if stage=='F2': assert cfg.fold==2024 and cfg.size=='1M'
            if stage=='F3': assert cfg.fold==2025 and cfg.size=='10M' and cfg.day_micro==512
    with pytest.raises(ValueError): replace(stages['F3'][0]['config'],size='50M').validate_research()

def test_daily_percentile_rank_ties_no_cross_date_fit():
    days=np.array([1,1,1,2,2,2]);p=np.array([3.,1.,1.,-1.,100.,2.])
    r=daily_rank(p,days);np.testing.assert_allclose(r[:3],[5/6,1/3,1/3])
    p[3:]+=1e6;np.testing.assert_array_equal(r,daily_rank(p,days))

def test_daily_shuffle_readonly_input_and_group_histograms():
    from research_reframe.l4.engineering_v2.trials import shuffled_daily_targets
    days=np.repeat([1,2],20);target=np.arange(40,dtype=np.float32);target.setflags(write=False)
    result=shuffled_daily_targets(days,target,20261128)
    assert not np.array_equal(result,target) and np.array_equal(target,np.arange(40))
    for day in [1,2]: np.testing.assert_array_equal(np.sort(result[days==day]),target[days==day])
