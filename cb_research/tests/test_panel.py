import pandas as pd
from cb_research.panel.build import trading_age

def test_listing_age_uses_calendar_before_research_start():
    cal=pd.to_datetime(['2019-12-25','2019-12-26','2019-12-27','2019-12-30','2019-12-31','2020-01-02','2020-01-03'])
    age=trading_age(cal,pd.to_datetime(['2020-01-02','2020-01-02','2020-01-03']),pd.to_datetime(['2019-12-25','2019-12-30','2019-12-30']))
    assert list(age)==[5,2,3]

def test_weekend_listing_maps_to_next_exchange_day():
    cal=pd.to_datetime(['2020-01-03','2020-01-06','2020-01-07'])
    age=trading_age(cal,pd.to_datetime(['2020-01-06']),pd.to_datetime(['2020-01-04']))
    assert age[0]==0
