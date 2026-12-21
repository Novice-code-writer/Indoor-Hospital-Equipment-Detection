"""Unified local entry point. Default: read-only checks of tables 14–26.

--build rebuilds numerical records and CSV/payload outputs, never XLSX/Word/images.
Export remains a separate explicit operation in the documented Node exporter.
"""
import argparse,json,subprocess,sys,time
from experiments.scripts.shared.revision_paths import CODE,PROJECT,WORKFLOW_RECORDS
from experiments.scripts.shared.table_registry import build_registry
from experiments.scripts.verification.revision_tables import snapshot,sha,verify_all

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true',help='Rebuild current CSV and payload from archived sources, then verify existing tables.')
    p.add_argument('--verify',action='store_true',help='Check saved tables and source paths (default).')
    args=p.parse_args(argv);WORKFLOW_RECORDS.mkdir(parents=True,exist_ok=True)
    before=snapshot();start=time.monotonic();steps=[]
    try:
        if args.build:
            for filename in ['experiments.scripts.response_models.revision_scenarios','experiments.scripts.workflows.additional_tables']:
                log=WORKFLOW_RECORDS/(filename.rsplit('.',1)[1]+'_last_run.log')
                with log.open('w',encoding='utf-8') as handle:
                    result=subprocess.run([sys.executable,'-u','-m',filename],cwd=PROJECT,stdout=handle,stderr=subprocess.STDOUT,encoding='utf-8',env=__import__('os').environ|{'PYTHONIOENCODING':'utf-8'})
                if result.returncode:raise RuntimeError(f'{filename} failed. See {log}')
                steps.append(filename);print('Completed',filename,flush=True)
        registry=build_registry();verification=verify_all()
        assert all(sha(path)==digest for path,digest in before.items()),'A protected document/table/image changed.'
        status=dict(passed=True,mode='build' if args.build else 'verify',steps=steps,registered_tables=len(registry),protected_files=len(before),elapsed_seconds=round(time.monotonic()-start,2))
        (WORKFLOW_RECORDS/'last_run.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(status,ensure_ascii=False),flush=True)
    finally:
        changed=[path for path,digest in before.items() if sha(path)!=digest]
        if changed:raise RuntimeError('Protected files changed: '+repr(changed))

if __name__=='__main__':main()
