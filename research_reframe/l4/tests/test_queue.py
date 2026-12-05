import json
import pytest
from research_reframe.l4.colab.queue_tool import enqueue,claim,status,collect

def test_claim_exclusive(tmp_path):
    enqueue(tmp_path,{'job':'one','argv':['-m','example']})
    lock,spec=claim(tmp_path); assert spec['job']=='one' and claim(tmp_path) is None
    assert status(tmp_path)==[{'job':'one','status':'running'}]
    with pytest.raises(FileExistsError): enqueue(tmp_path,{'job':'one','argv':[]})
    with pytest.raises(ValueError): enqueue(tmp_path,{'job':'../outside','argv':[]})
