from research_reframe.l4.engineering_v2.bounded_probe import Bounded

def test_trace_selects_one_final_microbatch_without_extra_optimizer_steps():
    class Fake:
        def __init__(self): self.states=[]
        def __enter__(self): self.states.append('start'); return self
        def __exit__(self,*args): self.states.append('stop')
    fake=Fake(); bounded=Bounded(fake)
    for cursor,(logical,last) in enumerate([(0,True),(3,False),(3,False),(3,True),(4,False),(4,True)]):
        bounded.microstep(cursor,dict(logical=logical,last=last)); bounded.step()
    assert fake.states==['start','stop']
    assert bounded.captured
