import argparse
from cb_research.panel.build import build
from cb_research.coverage import coverage
from cb_research.audit import verify_inputs,export_gaps

def panel_stage():
    p,t,idx=build();coverage(p,t,idx);verify_inputs();export_gaps()

def tracked_stage(name,fn):
    import json,uuid
    from datetime import datetime,timezone
    from cb_research.config import ROOT
    from cb_research.experiments import codehash
    log=ROOT/'research_log/attempts.jsonl';log.parent.mkdir(exist_ok=True)
    row=dict(attempt_id=name+'_'+uuid.uuid4().hex,role=name,utc=datetime.now(timezone.utc).isoformat(),code_sha256=codehash())
    def append(status,**kw):
        with log.open('a') as f:f.write(json.dumps(dict(row,status=status,**kw))+'\n')
    append('started')
    try: fn()
    except Exception as e: append('failed',error=repr(e));raise
    from cb_research.config import OUT
    append('completed',input_version=json.loads((OUT/'input_manifest.json').read_text())['version'])

def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['panel','all','backtest','attribution','factors','revision','extended'],default='all');args=a.parse_args()
    if args.stage in ['panel','all']:
        tracked_stage('panel_build',panel_stage)
    if args.stage in ['backtest','all']:
        from cb_research.experiments import experiments
        verify_inputs();tracked_stage('backtest_pipeline',experiments);verify_inputs()
    if args.stage in ['attribution','all']:
        from cb_research.attribution import run_attribution
        tracked_stage('attribution_pipeline',run_attribution)
    if args.stage in ['factors','all']:
        from cb_research.stage3 import run_stage3
        tracked_stage('stage3_pipeline',run_stage3)
    if args.stage in ['revision','all']:
        from cb_research.stage3_revision import run_revision
        tracked_stage('stage3_revision_pipeline',run_revision)
    if args.stage in ['extended','all']:
        from cb_research.stage3_extended import run_extended
        tracked_stage('stage3_extended_pipeline',run_extended)
if __name__=='__main__':main()
