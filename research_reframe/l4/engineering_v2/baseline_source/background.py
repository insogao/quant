"""Detached sequential A-D completion worker; stops before stage E."""
import subprocess,sys,traceback
from .common import CODE,DATA,write_json

def main():
    commands=[['research_reframe.l4.recover'],['research_reframe.l4.audit'],
        ['research_reframe.l4.pilot','throughput','--out',str(CODE/'runs/throughput')],
        ['research_reframe.l4.pilot','train','--out',str(CODE/'runs/pilot_1m'),'--steps','200'],
        ['research_reframe.l4.report']]
    try:
        for args in commands:
            if args[0].endswith('recover') and (DATA/'store/manifest.json').exists(): continue
            if args[0].endswith('audit') and (CODE/'coverage_evidence.json').exists(): continue
            if 'throughput' in args and (CODE/'runs/throughput/throughput.json').exists(): continue
            print('RUN',args,flush=True)
            subprocess.run([sys.executable,'-X','utf8','-m',*args],check=True)
        write_json(CODE/'background_done.json',dict(status='completed',stopped_before='E'))
    except BaseException:
        write_json(CODE/'background_failed.json',dict(status='failed',traceback=traceback.format_exc())); raise

if __name__=='__main__': main()
