"""v1 random target d plus D4; no target/future vector may enter context."""
import copy
import pytest
import torch
from research_reframe.l4.model import cross_loss,strict_past_context
from research_reframe.l4.engineering_v2.engine import loss_value
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.tests.test_shared_daily import sample


@pytest.mark.parametrize('patch_minutes',[15,5])
def test_every_random_target_excludes_itself_and_future(patch_minutes):
    torch.set_num_threads(1); torch.manual_seed(86)
    model=EngineeringL4(drop=0,patch_minutes=patch_minutes).eval()
    z=torch.randn(19,20,model.d,requires_grad=True); seen=torch.ones(19,20,dtype=torch.bool)
    d=torch.arange(1,20); w=torch.arange(19*20).reshape(19,20); p=torch.ones(19,dtype=torch.long)
    prediction=model.shared_cross(z.flatten(0,1),seen.flatten(),w,p,d)
    prediction.sum().backward(); excluded=torch.arange(20)[None,:]>=d[:,None]
    assert torch.count_nonzero(z.grad[excluded])==0
    changed=z.detach().clone(); changed[excluded]=torch.randn_like(changed[excluded])*100
    with torch.no_grad(): altered=model.shared_cross(changed.flatten(0,1),seen.flatten(),w,p,d)
    torch.testing.assert_close(prediction,altered,atol=0,rtol=0)
    context,valid=strict_past_context(model,z.detach(),seen,d)
    for i,target in enumerate(d.tolist()):
        torch.testing.assert_close(context[i,19-target:19],z.detach()[i,:target],atol=0,rtol=0)
        assert not valid[i,:19-target].any() and valid[i,19-target:].all()
        torch.testing.assert_close(context[i,-1],model.day_mask,atol=0,rtol=0)


@pytest.mark.parametrize('patch_minutes',[15,5])
def test_production_cross_matches_v1_random_d_with_d4(patch_minutes,monkeypatch):
    torch.set_num_threads(1); value,windows=sample(); torch.manual_seed(219)
    reference=EngineeringL4(drop=0,patch_minutes=patch_minutes).eval(); shared=copy.deepcopy(reference)
    expanded=tuple(t.index_select(0,windows.flatten()).reshape(9,20,*t.shape[1:]) for t in value)
    calls=[]; randint=torch.randint
    def draw(low,high,size,**kwargs):
        result=randint(low,high,size,**kwargs); calls.append((low,high,result.clone())); return result
    monkeypatch.setattr(torch,'randint',draw)
    torch.manual_seed(310); old=cross_loss(reference,*expanded); old.backward()
    old_draws=calls[:]; calls.clear(); torch.manual_seed(310)
    extra=dict(core=torch.arange(28),windows=windows,ends=windows[:,-1])
    req=dict(objective='pre',pre_branch='cross',count=9,total=9,cross_total=9)
    new,_=loss_value(shared,value,extra,req); new.backward()
    assert [(a,b) for a,b,_ in calls]==[(1,20),(1,shared.token_count)]
    assert all(torch.equal(a[2],b[2]) for a,b in zip(old_draws,calls))
    torch.testing.assert_close(old,new,rtol=1e-5,atol=1e-6)
    for (name,a),(_,b) in zip(reference.named_parameters(),shared.named_parameters()):
        assert (a.grad is None)==(b.grad is None),name
        if a.grad is not None: torch.testing.assert_close(a.grad,b.grad,rtol=3e-4,atol=2e-6,msg=name)
    print('RANDOM_D_V1_D4',patch_minutes,'loss_max_abs',float((old-new).abs().detach()),
          'gradient_max_abs',max(float((a.grad-b.grad).abs().max()) for a,b in zip(reference.parameters(),shared.parameters()) if a.grad is not None),flush=True)
