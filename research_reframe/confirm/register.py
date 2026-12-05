"""Register code and metadata only; does not open market observations."""
import json,sys,platform
from .core import *
from .run import fingerprint,claim

def main():
    home=Path(__file__).parent
    if (home/'FREEZE.json').exists(): raise FileExistsError('Already frozen; registration cannot be overwritten')
    for name in ['replay_cb.json','replay_s4.json']:
        replay=json.loads((home/name).read_text(encoding='utf8'))
        assert all(abs(r['error'])<1e-9 for r in replay['rows'])
    audit=audit_models(); claim(home/'MODEL_AUDIT.json',audit)
    frozen=dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),sources=fingerprint(),model_audit_sha256=digest(home/'MODEL_AUDIT.json'),python=sys.version,platform=platform.platform(),no_confirmation_run=True)
    claim(home/'FREEZE.json',frozen)
    entry=dict(trial_family='confirm',status='registered',timestamp=frozen['created_utc'],prereg=str(home/'PREREG_CONFIRM.md'),prereg_sha256=digest(home/'PREREG_CONFIRM.md'),freeze_sha256=digest(home/'FREEZE.json'),rules=['S1-L','S4-O K20','S5 systematic H3'],historical_read=False,holdout_read=False,replication_only=True)
    with (OUT/'research_log/attempts.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    print(json.dumps(entry,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
