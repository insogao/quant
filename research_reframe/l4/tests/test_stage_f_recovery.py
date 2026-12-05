import json
import numpy as np
import pytest
from research_reframe.l4.engineering_v2 import stage_f_report as report
from research_reframe.l4.engineering_v2.identity import RunManifest,bind,digest
from research_reframe.l4.engineering_v2.recovery import immutable_json,resolve_manifest,reserve_cuda_retry

def test_existing_stage_report_restart_preserves_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(report,'ROOT',tmp_path)
    job=tmp_path/'example';job.mkdir()
    (job/'done.json').write_text(json.dumps(dict(result=dict(best_epoch=0,best_score=.2,history=[dict(epoch=0,validation=dict(score=.2))]))))
    # No research comparisons needed to exercise the shared report commit path.
    report.report('engineering_fixture',[dict(job='example')])
    path=tmp_path/'engineering_fixture/summary.json';before=path.read_bytes();stamp=path.stat().st_mtime_ns
    (job/'session_later.json').write_text(json.dumps(dict(seconds=500)))
    report.report('engineering_fixture',[dict(job='example')])
    assert path.read_bytes()==before and path.stat().st_mtime_ns==stamp
    value=json.loads(path.read_text());value['runs'][0]['best_score']=.3;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='differs'):report.report('engineering_fixture',[dict(job='example')])

def test_source_only_migration_rejects_scientific_change(tmp_path):
    old=RunManifest(dict(job='job',code={'a.py':'old'},config={'fold':2025}))
    bind(tmp_path/'run_manifest.json',old)
    new=RunManifest(dict(job='job',code={'a.py':'new'},config={'fold':2025}))
    approval=dict(resume_manifests={'job':old.digest()},source_sha256=digest(new.to_dict()['code']),changed_paths=['a.py'])
    assert resolve_manifest(new,tmp_path,approval).digest()==old.digest()
    bad=RunManifest(dict(job='job',code={'a.py':'new'},config={'fold':2024}))
    with pytest.raises(ValueError,match='Scientific'):resolve_manifest(bad,tmp_path,approval)
    with pytest.raises(ValueError,match='source'):resolve_manifest(new,tmp_path,dict(approval,source_sha256='wrong'))

def test_retry_is_durable_and_only_once(tmp_path):
    (tmp_path/'last.pt').write_bytes(b'checkpoint');err=tmp_path/'error.log';err.write_text('CUDA error: an illegal memory access was encountered')
    assert reserve_cuda_retry(tmp_path,err)
    assert not reserve_cuda_retry(tmp_path,err)
    path=tmp_path/'gate.json';immutable_json(path,{'passed':True});immutable_json(path,{'passed':True})
    with pytest.raises(ValueError):immutable_json(path,{'passed':False})

def test_queue_restart_after_second_cuda_error_stays_stopped(tmp_path):
    from research_reframe.l4.engineering_v2.recovery import check_prior_cuda_failure
    (tmp_path/'last.pt').write_bytes(b'checkpoint')
    for n in [1,2]:
        error=tmp_path/f'error{n}.log';error.write_text('CUDA error: illegal memory access')
        (tmp_path/f'session_{n}.json').write_text(json.dumps(dict(returncode=1,stderr=str(error))))
        if n==1:check_prior_cuda_failure(tmp_path);check_prior_cuda_failure(tmp_path)
    with pytest.raises(RuntimeError,match='failed again'):check_prior_cuda_failure(tmp_path)

@pytest.mark.skipif(__import__('torch').cuda.is_available() is False,reason='CUDA diagnostic guard')
def test_diagnostic_shared_indices_reject_bounds(monkeypatch):
    import torch
    from research_reframe.l4.engineering_v2.model import EngineeringL4
    monkeypatch.setenv('L4_INDEX_ASSERT','1');model=EngineeringL4('1M').cuda()
    z=torch.zeros(3,model.d,device='cuda');seen=torch.ones(3,dtype=torch.bool,device='cuda')
    with pytest.raises(IndexError):model.shared_windows(z,seen,torch.tensor([[3]],device='cuda'))
