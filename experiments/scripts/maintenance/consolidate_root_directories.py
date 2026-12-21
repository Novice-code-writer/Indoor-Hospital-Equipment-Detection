"""Move legacy root directories into functional storage with hash receipts."""
from pathlib import Path
import ast, csv, hashlib, json, shutil

PROJECT=Path(__file__).resolve().parents[3]
OUT=PROJECT/'outputs/revision/records/root_consolidation_20261218'
ARCHIVE=PROJECT/'outputs/revision/archive/legacy_directories'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(p):
    p=p.resolve()
    assert p.is_relative_to(PROJECT.resolve()) and p!=PROJECT.resolve(),p
    return p
def move(src,dst):
    src=safe(src);dst=safe(dst)
    assert src.exists() and not dst.exists(),(src,dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.move(str(src),str(dst))
def update(p,fn):
    old=p.read_text('utf-8-sig');new=fn(old)
    if old!=new:
        backup=OUT/'code_before'/p.relative_to(PROJECT);backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,backup)
        p.write_text(new,encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'migration.json').exists(),'Already migrated.'
    roots=['supplementary_area_weighting','revision_learning_extension','legacy_response','legacy_response_bundle','paper_reference']
    collisions={}
    for kind in ['records','materials']:
        for p in (PROJECT/'supplementary_area_weighting'/kind).iterdir():
            if (PROJECT/'outputs/revision'/kind/p.name).exists():
                collisions[f'supplementary_area_weighting/{kind}/{p.name}']=f'outputs/revision/{kind}/legacy_metadata/{p.name}'
    mappings={**collisions,
      'supplementary_area_weighting/records':'outputs/revision/records',
      'supplementary_area_weighting/materials':'outputs/revision/materials',
      'supplementary_area_weighting':'outputs/revision/archive/legacy_directories/supplementary_area_weighting',
      **{n:'outputs/revision/archive/legacy_directories/'+n for n in roots[1:]}}
    def remap(name):
        for a,b in mappings.items():
            if name==a or name.startswith(a+'/'):return b+name[len(a):]
        return name
    files=[]
    for name in roots:
        for p in (PROJECT/name).rglob('*'):
            if p.is_file():
                rel=p.relative_to(PROJECT).as_posix();files.append(dict(previous=rel,current=remap(rel),sha256=sha(p),bytes=p.stat().st_size))
    # Snapshot all Word/Excel/image and original CSV artifacts outside moved roots.
    protected={}
    for folder in [PROJECT.parents[1],PROJECT.parents[1]/'翟博明 图表',PROJECT/'jove_submission',PROJECT/'data/paper_tables']:
        paths=folder.rglob('*') if folder in [PROJECT/'jove_submission',PROJECT/'data/paper_tables'] else folder.iterdir()
        for p in paths:
            if p.is_file() and not p.name.startswith('~') and p.suffix.lower() in ['.docx','.xlsx','.png','.jpg','.csv']:
                protected[str(p)]=sha(p)
    checks=PROJECT/'checksums.json';shutil.copy2(checks,OUT/'checksums_before.json')
    (OUT/'migration_plan.json').write_text(json.dumps(dict(files=files,protected=protected),ensure_ascii=False,indent=2),encoding='utf-8')
    # Preflight all target directories before moving any source.
    for kind in ['records','materials']:
        for p in (PROJECT/'supplementary_area_weighting'/kind).iterdir():assert not (PROJECT/remap(p.relative_to(PROJECT).as_posix())).exists(),p
    for name in roots:assert not (ARCHIVE/name).exists()
    for kind in ['records','materials']:
        parent=PROJECT/'supplementary_area_weighting'/kind
        for p in list(parent.iterdir()):move(p,PROJECT/remap(p.relative_to(PROJECT).as_posix()))
        safe(parent).rmdir()
    for name in roots:move(PROJECT/name,ARCHIVE/name)
    assert all((PROJECT/x['current']).is_file() and sha(PROJECT/x['current'])==x['sha256'] for x in files)
    config=PROJECT/'data/revision/configs/area_weighting.json';config.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ARCHIVE/'supplementary_area_weighting/code/parameters.json',config)
    # Activity modules keep results under outputs/revision and inputs under data.
    scripts=PROJECT/'experiments/scripts'
    for p in scripts.rglob('*.py'):
        if p==Path(__file__).resolve() or 'maintenance' in p.relative_to(scripts).parts:continue
        def edit(t):
            t=t.replace("LEGACY=PROJECT/'supplementary_area_weighting'","LEGACY=PACKAGE  # Compatibility variable; current results live under outputs/revision.")
            t=t.replace('PROJECT = PACKAGE.parent',"PROJECT = __import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT")
            t=t.replace('PROJECT=PACKAGE.parent',"PROJECT=__import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT")
            t=t.replace('PROJECT = ROOT.parent',"PROJECT = __import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT")
            t=t.replace('PROJECT=ROOT.parent',"PROJECT=__import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT")
            t=t.replace("ROOT.parent/'data'","__import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT/'data'")
            t=t.replace("PACKAGE/'code/parameters.json'","__import__('experiments.scripts.shared.revision_paths',fromlist=['INPUTS']).INPUTS/'configs/area_weighting.json'")
            # Old code names remain historical keys for code_layout.json only.
            t=t.replace('supplementary_area_weighting/materials','outputs/revision/materials').replace('supplementary_area_weighting/records','outputs/revision/records')
            if p.name=='revision_readme.py':
                start=t.index(" legacy=PROJECT/'revision_learning_extension'")
                end=t.index(" marker='[classified project layout",start)
                t=t[:start]+t[end:]
                t=t.replace('| `revision_learning_extension/code/` | 旧路径兼容入口，活动实现已迁入功能目录 |','| `outputs/revision/archive/legacy_directories/` | 旧目录完整归档，仅作历史查阅 |')
                t=t.replace('原始分支记录继续位于`supplementary_area_weighting`','原始分支记录位于`outputs/revision/records`，图片及来源表位于`outputs/revision/materials`')
                t=t.replace('旧`code`目录仅保留兼容入口，实际代码按功能目录维护。','旧代码目录归档在`outputs/revision/archive/legacy_directories`，实际代码按功能目录维护。')
                t=t.replace('按来源位置保留','已迁入统一记录目录')
            return t
        update(p,edit)
    # Keep the historical key-to-active-code mapping; only source records move.
    for p in [PROJECT/'jove_submission/README.md']:
        update(p,lambda t:t.replace('../supplementary_area_weighting/records','../outputs/revision/records'))
    old_checks=json.loads(checks.read_text('utf-8'))
    checks.write_text(json.dumps({remap(k.replace('\\','/')):v for k,v in old_checks.items()},ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(sha(Path(p))==h for p,h in protected.items())
    for p in scripts.rglob('*.py'):ast.parse(p.read_text('utf-8-sig'))
    report=dict(files=files,directory_mappings=mappings,protected=protected,migrated_files=len(files),verified_byte_identical=True,root_directories_remaining=sorted(p.name for p in PROJECT.iterdir() if p.is_dir()))
    (OUT/'migration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (PROJECT/'data/revision/directory_migration.json').write_text(json.dumps(dict(directory_mappings=mappings,receipt='outputs/revision/records/root_consolidation_20261218/migration.json'),ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('# Root directory consolidation\n\nActive code: experiments/scripts/. Source records: outputs/revision/records/. Source tables and images: outputs/revision/materials/. Weighting config: data/revision/configs/area_weighting.json. Historical directories: outputs/revision/archive/legacy_directories/. migration.json records every old/new path and SHA-256; all relocated files were verified byte-identical before any subsequent workflow run. Code snapshots and prior checksums are retained here. Original Word, Excel, manuscript images and CSV result values are protected. Historical records retain original path strings for provenance; use directory_migration.json to locate their current files. Archived wrapper scripts are not current entry points.\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['files','protected']},ensure_ascii=False))

if __name__=='__main__':main()
