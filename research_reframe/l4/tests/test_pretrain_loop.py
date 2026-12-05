import copy
import numpy as np
import torch
import pytest
from research_reframe.l4.checkpoint import save,load
from research_reframe.l4.engineering_v2.config import Config
from research_reframe.l4.engineering_v2.data import Reader,to_device
from research_reframe.l4.engineering_v2.engine import train,loss_value
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.plan import make_requests
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture

def test_sequential_branch_backward_matches_joint_graph_without_double_count(tmp_path):
    torch.set_num_threads(1); store,dataset=dataset_fixture(tmp_path)
    cfg=Config(logical_batch=4,day_micro=10,block_days=2)
    requests=make_requests(store,np.arange(8),cfg,'pre',endpoint_set=np.array([1,3,5,7]))
    torch.manual_seed(92); original=EngineeringL4().cpu(); sequential=copy.deepcopy(original)
    old_opt=original.optimizer('F0'); new_opt=sequential.optimizer('F0')
    torch.manual_seed(500)
    with Reader(dataset,0,1,pin_memory=False) as reader:
        for req,item in zip(requests,__import__('research_reframe.l4.engineering_v2.ssl_global',fromlist=['items']).items(original,reader,requests)):
            old_opt.zero_grad(set_to_none=True); value=to_device(item,'cpu')
            loss,_=loss_value(original,value,item['extra'],req); loss.backward()
            torch.nn.utils.clip_grad_norm_(original.parameters(),1.,foreach=True); old_opt.step()
    expected_rng=torch.get_rng_state().clone()
    torch.manual_seed(500)
    with Reader(dataset,0,1,pin_memory=False) as reader: result=train(sequential,new_opt,reader,requests)
    assert result['optimizer_steps']==2 and result['samples']==8 and torch.equal(expected_rng,torch.get_rng_state())
    for key,value in original.state_dict().items(): torch.testing.assert_close(value,sequential.state_dict()[key],rtol=1e-5,atol=1e-6)

def test_random_day_pretraining_spawn_resume_is_bitwise(tmp_path):
    torch.set_num_threads(1); store,dataset=dataset_fixture(tmp_path)
    cfg=Config(logical_batch=4,day_micro=6,block_days=2)
    requests=make_requests(store,np.arange(8),cfg,'pre',endpoint_set=np.array([1,3,5,7]))
    class Interrupted(Exception): pass
    def run(workers,interrupt):
        torch.manual_seed(713); model=EngineeringL4().cpu(); opt=model.optimizer('F0')
        offset=0
        if interrupt:
            def commit(cursor,steps):
                save(tmp_path/'pretraining.pt',model,opt,dict(offset=cursor))
                raise Interrupted()
            with Reader(dataset,workers,1,pin_memory=False) as reader:
                with pytest.raises(Interrupted): train(model,opt,reader,requests,checkpoint=commit)
            model=EngineeringL4().cpu(); opt=model.optimizer('F0')
            offset=load(tmp_path/'pretraining.pt',model,opt)['cursor']['offset']
        with Reader(dataset,workers,1,pin_memory=False) as reader: train(model,opt,reader,requests,start=offset)
        return model.state_dict(),torch.get_rng_state()
    serial,rng=run(0,False); resumed,restored_rng=run(2,True)
    assert torch.equal(rng,restored_rng)
    assert all(torch.equal(value,resumed[key]) for key,value in serial.items())
