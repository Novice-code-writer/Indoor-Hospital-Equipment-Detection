"""Record checksums for the explicitly authorized code/layout migration."""
import json,hashlib
from experiments.scripts.shared.revision_paths import PROJECT,CODE,INPUTS

def main():
    layout=json.loads((INPUTS/'code_layout.json').read_text('utf-8'))
    path=PROJECT/'checksums.json';checks=json.loads(path.read_text('utf-8'))
    cleanup=PROJECT/'outputs/revision/records/cleanup_20261218/deletion_plan.json'
    if cleanup.exists():
        removed={r['path'] for r in json.loads(cleanup.read_text('utf-8'))['files']}
        checks={name:digest for name,digest in checks.items() if name.replace('\\','/') not in removed}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    authorized=set(layout['code_moves'])|{'README.md','experiment.py','jove_submission/README.md','supplementary_area_weighting/README.md'}
    for name in authorized:
        if name in checks and (PROJECT/name).is_file():checks[name]=sha(PROJECT/name)
    for file in CODE.rglob('*'):
        if file.is_file() and file.suffix in ['.py','.mjs'] and '__pycache__' not in file.parts and 'node_modules' not in file.parts:checks[file.relative_to(PROJECT).as_posix()]=sha(file)
    for name in ['experiments/requirements-revision.txt','experiments/requirements-revision-plots.txt','experiments/scripts/README.md','data/revision/README.md','data/revision/code_layout.json']:
        checks[name]=sha(PROJECT/name)
    note_audit=PROJECT/'outputs/revision/records/note_consolidation_20261218/change_audit.json'
    if note_audit.exists():
        for item in json.loads(note_audit.read_text('utf-8'))['files']:
            name=item['path']
            if name in checks and (PROJECT/name).is_file():checks[name]=sha(PROJECT/name)
    path.write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Authorized code/layout checksums recorded; historical unrelated entries retained.')

if __name__=='__main__':main()
