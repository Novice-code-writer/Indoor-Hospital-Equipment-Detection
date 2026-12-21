"""Optional Excel export using bundled Node and artifact-tool; not a data rebuild."""
import argparse,os,subprocess
from pathlib import Path
from experiments.scripts.shared.revision_paths import CODE,PROJECT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',choices=['14-23','24-26','all'],default='all')
    p.add_argument('--check-runtime',action='store_true',help='Check export dependencies without touching Excel.')
    args=p.parse_args()
    root=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
    node=Path(os.environ.get('JOVE_NODE_EXE',str(root/'bin/node.exe')))
    modules=Path(os.environ.get('JOVE_NODE_MODULES',str(root/'node_modules')))
    if not node.is_file() or not (modules/'@oai/artifact-tool').is_dir():
        raise FileNotFoundError('Node/artifact-tool unavailable. Set JOVE_NODE_EXE and JOVE_NODE_MODULES to an existing runtime.')
    if args.check_runtime:print('Node and artifact-tool are available. No Excel files changed.');return
    link=CODE/'node_modules';created=False
    if not link.exists():
        if os.name=='nt':
            escaped=lambda s:str(s).replace("'","''")
            subprocess.run(['powershell','-NoProfile','-Command',f"New-Item -ItemType Junction -Path '{escaped(link)}' -Target '{escaped(modules)}' | Out-Null"],check=True)
        else:link.symlink_to(modules,target_is_directory=True)
        created=True
    elif link.resolve()!=modules.resolve():raise RuntimeError('An unrelated code/node_modules already exists; preserve it and use the matching runtime.')
    try:
        flags=[[]] if args.tables=='14-23' else [['--completion']] if args.tables=='24-26' else [[],['--completion']]
        for extra in flags:
            subprocess.run([str(node),str(CODE/'reporting/export_revision_tables.mjs'),*extra],cwd=PROJECT,check=True)
    finally:
        # Remove only the junction/symlink created here, never its target contents.
        if created and link.resolve()==modules.resolve():
            if os.name=='nt':os.rmdir(link)
            else:link.unlink()

if __name__=='__main__':main()
