"""Idempotent run/epoch events; legacy result payloads are never inspected."""
import json
from ..common import OUT,attempt

class Ledger:
    def __init__(self,job,manifest,config):
        self.job=job; self.manifest=manifest; self.config=config; self.id=config.scope+':'+job+':'+manifest.digest()
    def history(self):
        result=[]
        with (OUT/'research_log/attempts.jsonl').open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('attempt_id')==self.id: result.append({k:row.get(k) for k in ['status','epoch','timestamp']})
        return result
    def event(self,status,**fields):
        old=self.history()
        if status=='started' and old:
            if any(x['status']=='completed' for x in old): return
            if old[-1]['status'] not in ['failed','completed','paused']: self.event('failed',error='Interrupted before terminal event; committed checkpoint is resumed')
            status='resumed'
        if status=='completed' and any(x['status']=='completed' for x in old): return
        if status=='epoch_completed' and any(x['status']==status and x['epoch']==fields.get('epoch') for x in old): return
        attempt(status,self.job,scope=self.config.scope,fold=self.config.fold,seed=self.config.seed,attempt_id=self.id,engineering='engineering_v2',protocol='v1.2',run_manifest_sha256=self.manifest.digest(),test_access=False,**fields)
