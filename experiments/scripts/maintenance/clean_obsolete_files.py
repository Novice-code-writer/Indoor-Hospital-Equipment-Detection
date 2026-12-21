"""Delete scoped obsolete artifacts after saving a hash inventory and safeguards."""
from pathlib import Path
from collections import Counter
import hashlib,json
from experiments.scripts.shared.revision_paths import PROJECT,BASE,RECORDS

OUT=RECORDS/'cleanup_20261218'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(p):
    p=p.resolve()
    assert p!=PROJECT.resolve() and p.is_relative_to(PROJECT.resolve()),p
    assert not p.is_symlink(),p
    return p

def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'deletion_receipt.json').exists(),'Cleanup already applied.'
    targets={}
    legacy=PROJECT/'outputs/revision/archive/legacy_directories'
    for name in ['legacy_response','legacy_response_bundle','revision_learning_extension']:
        folder=safe(legacy/name)
        assert folder.is_dir()
        for p in folder.rglob('*'):
            if p.is_file():targets[p]='Superseded standalone package or obsolete compatibility directory; current functional implementation and inputs retained.'
    # Only explicit forwarding stubs; unique historical method/configuration files remain.
    for p in (legacy/'supplementary_area_weighting/code').glob('*'):
        if p.is_file() and p.suffix in ['.py','.mjs'] and 'Compatibility entry' in p.read_text('utf-8-sig')[:350]:
            targets[p]='Obsolete forwarding stub; active target is registered under experiments/scripts.'
    for p in PROJECT.rglob('*'):
        if p.is_file() and ('__pycache__' in p.parts or p.suffix.lower() in ['.pyc','.pyo']):targets[p]='Regenerable Python bytecode cache.'
    render_groups=['completion_20261218','source_completion_20261218','hardware_reply_correction_20261218','word_sync_20261218','response_updates_20261218','rebuttal_20261217']
    for name in render_groups:
        for p in (RECORDS/name).iterdir():
            if p.is_file() and (p.suffix.lower() in ['.png','.pdf','.ndjson'] or p.suffix.lower()=='.xlsx' and (p.name.startswith('authored_') or p.name=='materials_authored.xlsx')):
                targets[p]='Temporary Word/Excel rendering or authoring scratch output; source documents and audit JSON retained.'
    for p in targets:safe(p)
    # Article, review, materials and output datasets are frozen; only the exact
    # allowlist above is removed. Preserve byte hashes for every remaining file.
    remaining={str(p.relative_to(PROJECT)):sha(p) for p in PROJECT.rglob('*') if p.is_file() and p not in targets and not p.is_relative_to(OUT)}
    external={str(p):sha(p) for p in BASE.iterdir() if p.is_file() and not p.name.startswith('~') and p.suffix.lower() in ['.docx','.xlsx','.txt']}
    from docx import Document
    manuscript=next(p for p in BASE.glob('*manuscript.docx') if not p.name.startswith('~'))
    paragraphs=Document(manuscript).paragraphs
    assert any('Figure 1.' in p.text for p in paragraphs) and any('Table S8.' in p.text for p in paragraphs)
    registry=json.loads((RECORDS/'table_workflow/table_registry.json').read_text('utf-8'))
    for row in registry:
        for rel in row['generator_files']+row['source_csv']+row['result_csv']:
            assert PROJECT/rel not in targets,rel
    receipt=[dict(path=p.relative_to(PROJECT).as_posix(),sha256=sha(p),bytes=p.stat().st_size,reason=reason) for p,reason in sorted(targets.items())]
    (OUT/'deletion_plan.json').write_text(json.dumps(dict(files=receipt,external_protected=external,remaining_file_hashes=remaining,article_paragraphs_read=len(paragraphs)),ensure_ascii=False,indent=2),encoding='utf-8')
    for p in sorted(targets):
        p=safe(p)
        try:
            p.unlink()  # Exact verified file path only; no wildcard or recursive deletion.
        except PermissionError:
            import stat
            p.chmod(p.stat().st_mode | stat.S_IWRITE)
            p.unlink()
    # Remove emptied candidate directories from the bottom upward, within workspace.
    for p in sorted([p for p in PROJECT.rglob('*') if p.is_dir()],key=lambda p:len(p.parts),reverse=True):
        if not any(p.iterdir()) and (p.is_relative_to(legacy) or '__pycache__' in p.parts):safe(p).rmdir()
    assert all(sha(PROJECT/p)==h for p,h in remaining.items())
    assert all(sha(Path(p))==h for p,h in external.items())
    result=dict(deleted_files=len(receipt),deleted_bytes=sum(x['bytes'] for x in receipt),reason_counts=dict(Counter(targets.values())),all_other_project_files_unchanged=True,author_documents_and_workbooks_unchanged=True,protected_remaining_files=len(remaining),external_protected_files=len(external))
    (OUT/'deletion_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('# Obsolete-artifact cleanup\n\ndeletion_plan.json records exact removed paths, SHA-256, sizes and reasons, plus protected-file hashes. deletion_receipt.json summarizes completed deletions. Removed: superseded analysis packages, obsolete forwarding stubs, Python bytecode and temporary Word/Excel render outputs. Preserved: article/review/materials files, original images, weights, datasets, results, functional code, unique historical method/configuration sources, audit JSON and document restoration backups.\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
