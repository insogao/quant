import datetime as dt
import polars as pl
from research_reframe.execution_v2 import build_flags

def test_forward_execution_flags_align_to_signal_date_and_correct_split():
    p=pl.DataFrame({'date':[dt.date(2023,1,1)+dt.timedelta(days=i) for i in range(3)],'symbol':['600000.XSHG']*3,'day_id':[0,1,2],'open':[10.,5.5,5.5],'high':[10.1,5.5,5.6],'low':[9.9,5.5,5.4],'prev_close':[10.,10.,5.5],'factor':[1.,2.,2.],'amount':[1e8]*3})
    f=build_flags(p,save=False)
    assert f['open_upper'][0] and f['one_price_upper'][0]
    assert f['open_board'][0] and not f['possible_st5'][0]
    assert not f['open_upper'][1] and f['open_upper'][2] is None

def test_missing_next_session_is_unknown_not_filled():
    p=pl.DataFrame({'date':[dt.date(2023,1,1),dt.date(2023,1,3)],'symbol':['600000.XSHG']*2,'day_id':[0,2],'open':[10.,11.],'high':[10.1,11.],'low':[9.9,11.],'prev_close':[10.,10.],'factor':[1.,1.],'amount':[1e8]*2})
    f=build_flags(p,save=False)
    assert f['open_upper'][0] is None
