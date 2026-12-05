from dataclasses import replace
import numpy as np
import torch
import pytest
from research_reframe.l4.engineering_v2.runtime import EpochRunner,PauseRequested
from research_reframe.l4.engineering_v2.identity import RunManifest
from research_reframe.l4.engineering_v2.config import Config
from research_reframe.l4.engineering_v2.data import Reader
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.plan import make_requests
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture

def test_requested_pause_commits_then_resumes_without_duplicate_updates(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False); torch.set_num_threads(1)
    store,dataset=dataset_fixture(tmp_path); cfg=Config(logical_batch=4,day_micro=6)
    manifest=RunManifest(dict(fixture=True,version='pause-test')); marker=tmp_path/'PAUSE.request'
    def plans(epoch): return make_requests(store,np.arange(8),replace(cfg,seed=cfg.seed+epoch),'fine',targets=np.arange(8,dtype=np.float32))
    def experiment(interrupt):
        torch.manual_seed(221); model=EngineeringL4().cpu(); opt=model.optimizer('F2'); folder=tmp_path/('paused' if interrupt else 'plain')
        def fault(point,state):
            if point=='prefetched_unconsumed' and not marker.exists(): marker.write_text('pause')
        with Reader(dataset,0,1,pin_memory=False) as reader:
            runner=EpochRunner(model,opt,reader,manifest,folder,plans,lambda epoch:dict(score=.1),epochs=2,patience=None,fault=fault if interrupt else None,pause_file=marker)
            if interrupt:
                with pytest.raises(PauseRequested): runner.run()
                assert runner.state.offset>0 and (folder/'last.pt').exists()
                marker.rename(marker.with_suffix('.handled'))
                model=EngineeringL4().cpu(); opt=model.optimizer('F2')
                runner=EpochRunner(model,opt,reader,manifest,folder,plans,lambda epoch:dict(score=.1),epochs=2,patience=None,pause_file=marker)
            result=runner.run()
        return result,model.state_dict(),torch.get_rng_state()
    expected,weights,rng=experiment(False); resumed,other,resumed_rng=experiment(True)
    assert expected['global_optimizer_steps']==resumed['global_optimizer_steps']==4
    assert torch.equal(rng,resumed_rng) and all(torch.equal(v,other[k]) for k,v in weights.items())
