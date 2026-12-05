from datetime import date
import polars as pl
import pytest
from research_reframe.l4.engineering_v2.content_audit import verify_file,projection
from research_reframe.l4.engineering_v2.job_specs import jobs

def test_content_and_projection_changes_detected_without_key_changes(tmp_path):
    path=tmp_path/'panel.parquet'
    frame=pl.DataFrame({'symbol':['a','a'],'date':[date(2024,1,1),date(2026,10,1)],'truth':[1.,99.]})
    frame.write_parquet(path); digest=verify_file(path); projected=projection(path,['symbol','date','truth'],2025)
    frame.with_columns(pl.when(pl.col('date')<date(2025,1,1)).then(2.).otherwise(pl.col('truth')).alias('truth')).write_parquet(path)
    with pytest.raises(ValueError): verify_file(path,digest)
    assert projection(path,['symbol','date','truth'],2025)['sha256']!=projected['sha256']
    assert projected['rows']==1

def test_noise_queue_and_report_entry():
    from research_reframe.l4.engineering_v2.grid_report import main
    q=jobs(); assert callable(main) and len(q)==27
    for seed in [20261129,20261130]:
        added=[r for r in q[17:] if r['config'].seed==seed]
        assert len(added)==5 and sum(r['config'].kind=='pretrain' for r in added)==1
        assert all(r.get('pretrained','').endswith(str(seed)) for r in added if r['job'].startswith('pre_100_F'))

def test_full_27_job_report_fixed_epochs_seeds_and_holm(tmp_path,monkeypatch):
    import json
    import numpy as np
    from research_reframe.l4.engineering_v2 import grid_report as report
    from research_reframe.l4.engineering_v2.identity import RunManifest,bind
    root=tmp_path/'runs'; code=tmp_path/'code'; budget=code/'engineering_v2/results'; budget.mkdir(parents=True)
    (budget/'v12_budget.json').write_text(json.dumps({'1M':{'total_hours':8.,'reserved_hours':10.4}}))
    monkeypatch.setattr(report,'ROOT',root); monkeypatch.setattr(report,'CODE',code)
    monkeypatch.setattr(report,'build',lambda cfg,job,pre=None:RunManifest(dict(job=job,seed=cfg.seed)))
    for number,spec in enumerate(jobs()):
        folder=root/spec['job']; folder.mkdir(parents=True)
        day=pl.DataFrame({'day':list(range(20)),'ic':np.linspace(.01,.06,20)+number*.0001,'n':[100]*20})
        daily=folder/'daily.parquet'; pl.concat([day.with_columns(pl.lit('all').alias('scope')),day.with_columns(pl.lit('ex_open_limit').alias('scope'))]).write_parquet(daily)
        metric=dict(ic=.03+number*.0001,hac6_t=2.,delta_ic=.001,paired_hac6_t=1.)
        validation=dict(all=metric,ex_open_limit=metric,daily_file=str(daily))
        result=dict(best_epoch=2,best_score=.03,epochs=3,global_optimizer_steps=12,history=[dict(epoch=i,validation=validation) for i in range(3)])
        bind(folder/'done.json',report.build(spec['config'],spec['job']),result=result)
    report.main(); result=json.loads((root/'grid_summary.json').read_text())
    assert len(result['runs'])==27 and len(result['preregistered_holm'])==18
    assert all(r['fixed_epochs']['8'] is None for r in result['runs'] if r['kind']=='fine')
    assert all(0<=r['p_two_sided_normal']<=r['holm_p']<=1 for r in result['preregistered_holm'])
    assert all(len(v['seeds'])==3 for v in result['seed_noise'].values())
