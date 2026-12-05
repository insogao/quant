import copy,json
from dataclasses import replace
import numpy as np
import pytest
import torch
from research_reframe.l4.checkpoint import save,load
from research_reframe.l4.engineering_v2.config import Config
from research_reframe.l4.engineering_v2.identity import RunManifest,bind,verify,request_plan_sha256
from research_reframe.l4.engineering_v2.runtime import EpochRunner
from research_reframe.l4.engineering_v2.data import Reader
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.plan import make_requests
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture

def test_manifest_canonical_immutable_and_mismatch_rejected_before_load(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    first=RunManifest({'seed':9,'code':{'b':'b','a':'a'}}); same=RunManifest({'code':{'a':'a','b':'b'},'seed':9})
    assert first.digest()==same.digest(); edited=first.to_dict(); edited['seed']=10; assert first.digest()==same.digest()
    model=torch.nn.Linear(2,1); opt=torch.optim.AdamW(model.parameters()); save(tmp_path/'c.pt',model,opt,{},manifest=first)
    weights=copy.deepcopy(model.state_dict()); rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='identity mismatch'): load(tmp_path/'c.pt',model,opt,manifest=RunManifest(edited))
    assert torch.equal(rng,torch.get_rng_state()) and all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    bind(tmp_path/'done.json',first,result={'ok':True})
    with pytest.raises(ValueError): bind(tmp_path/'done.json',RunManifest(edited))

def test_request_plan_binds_order_targets_and_full_cursor():
    request=dict(rows=np.array([2,1]),target=np.array([.1,.2],np.float32),last=True,logical=0)
    original=request_plan_sha256([request]); request['rows']=request['rows'][::-1].copy()
    assert request_plan_sha256([request])!=original

@pytest.mark.parametrize('point',['epoch_end','after_validation','early_stop','prefetched_unconsumed','before_best_commit'])
def test_real_loop_resume_epoch_validation_earlystop_prefetch(tmp_path,monkeypatch,point):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False); torch.set_num_threads(1)
    store,dataset=dataset_fixture(tmp_path); cfg=Config(logical_batch=4,day_micro=6,block_days=2)
    manifest=RunManifest(dict(version='v1.1',seed=85,logical_batch=4,fixture=True))
    def plans(epoch): return make_requests(store,np.arange(8),replace(cfg,seed=cfg.seed+epoch),'fine',targets=np.arange(8,dtype=np.float32))
    class Crash(Exception): pass
    def experiment(folder,interrupt):
        torch.manual_seed(85); np.random.seed(85); model=EngineeringL4().cpu(); opt=model.optimizer('F2'); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
        calls=[]
        def evaluation(epoch):
            calls.append(epoch)
            # Validation consumes RNG, so replaying a committed validation would
            # change the next epoch's dropout and fail the weight comparison.
            torch.rand(3); np.random.random(3)
            return {'score':[.1,.09,.08,.07][epoch]}
        fired=[False]
        def fault(name,state):
            if interrupt and not fired[0] and name==point:
                fired[0]=True; raise Crash()
        with Reader(dataset,workers=2,prefetch_factor=2,pin_memory=False) as reader:
            runner=EpochRunner(model,opt,reader,manifest,folder,plans,evaluation,epochs=4,patience=2,scheduler=scheduler,checkpoint_seconds=0,fault=fault)
            try: result=runner.run()
            except Crash:
                reader.close()
                model=EngineeringL4().cpu(); opt=model.optimizer('F2'); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
                runner=EpochRunner(model,opt,reader,manifest,folder,plans,evaluation,epochs=4,patience=2,scheduler=scheduler,checkpoint_seconds=0)
                result=runner.run()
        return result,{k:v.detach().clone() for k,v in model.state_dict().items()},calls,scheduler.state_dict()
    expected,weights,calls,schedule=experiment(tmp_path/'plain',False)
    actual,other,other_calls,other_schedule=experiment(tmp_path/'resumed',True)
    assert expected['epochs']==actual['epochs']==3 and actual['global_optimizer_steps']==expected['global_optimizer_steps']==6
    assert calls==other_calls==[0,1,2] and schedule==other_schedule
    assert all(torch.equal(v,other[k]) for k,v in weights.items())
    assert [h['train']['mean_loss'] for h in expected['history']]==[h['train']['mean_loss'] for h in actual['history']]
    # Restart after early stop / before done cannot train an extra epoch.
    assert actual['stop_reason']=='early_stopping'
