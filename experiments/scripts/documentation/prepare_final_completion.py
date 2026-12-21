"""Prepare current-host metadata, original-source citations and dataset receipts."""
from pathlib import Path
import csv,hashlib,json,re,shutil,subprocess,zipfile,html,importlib.util
from lxml import etree as E
from experiments.scripts.documentation.reference_sources import OUT
from experiments.scripts.documentation.complete_source_metadata import sha
from experiments.scripts.shared.revision_paths import BASE,PROJECT

def validation_inputs(rows):
    paths=[PROJECT/'experiments/weights/yolov8n.pt',*sorted((PROJECT/'experiments/reports/matched_detection/20261020_115646/frozen_weights').glob('*.pt'))]
    weights=[]
    for p in paths:
        with zipfile.ZipFile(p) as z:has_pickle=any(x.endswith('/data.pkl') or x=='data.pkl' for x in z.namelist())
        weights.append(dict(path=p.relative_to(PROJECT).as_posix(),bytes=p.stat().st_size,sha256=sha(p),zip_container_valid=True,contains_pytorch_data_pickle=has_pickle,model_deserialization_executed=False))
    videos=[p for folder in ['data','experiments'] for ext in ['*.mp4','*.avi'] for p in (PROJECT/folder).rglob(ext)]
    result=dict(source_image_paths_checked=len(rows),source_image_paths_present=sum(Path(r['image']).is_file() for r in rows),weights=weights,source_video_files_in_data_and_experiments=len(videos),torch_present_in_analysis_runtime=importlib.util.find_spec('torch') is not None,network_inference_executed=False,training_executed=False,fp16_gpu_validation_executed=False,scope='Container and source-path inventory only; no checkpoint deserialization or network execution.')
    (OUT/'validation_readiness.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[next(BASE.glob('*manuscript.docx')),next(BASE.glob('*12.19*.docx')),next(BASE.glob('*Materials.xlsx'))]
    before=[]
    for n,f in enumerate(files):
        backup=OUT/f'before_{n}{f.suffix}'
        if backup.exists():assert sha(backup)==sha(f),'Inspect existing completion before preparing again.'
        else:shutil.copy2(f,backup)
        before.append(dict(path=str(f),backup=str(backup),before_sha256=sha(f)))
    (OUT/'before.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
    cpu=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command','Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress'],encoding='utf-8-sig'))
    config=Path.home()/'.codex/config.toml'
    model=re.search(r'(?m)^model\s*=\s*"([^"]+)"',config.read_text('utf-8-sig'))[1]
    env=dict(checked_on='2026-12-18',cpu=cpu,model_configuration=model,model_configuration_source='User-level .codex/config.toml, model key only',scope='Current revision/analysis environment. This does not identify the historical detector-training CPU or the image-generation model used for existing figure assets.',drawio_version_required=False)
    (OUT/'current_environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf-8')
    material_edits=[
      dict(cell='C3',value='Intel Core i5-4590'),
      dict(cell='D3',value='Current revision and analysis workstation: Intel Core i5-4590, 3.30 GHz, 4 cores and 4 logical processors. The archived detector-training CPU was not retained; the archived GPU benchmark is documented separately.'),
      dict(cell='C5',value='draw.io (diagrams.net)'),
      dict(cell='D5',value='Manual preparation of the Figure 1 architecture diagram using GPT-generated reference illustrations.'),
      dict(cell='C6',value=model),
      dict(cell='D6',value=f'OpenAI GPT; the current local Codex configuration selects {model} for revision assistance. GPT supplied reference illustrations for Figure 1 and assisted other figures; the model identifier used for those existing image assets was not retained.')]
    (OUT/'material_plan.json').write_text(json.dumps(dict(path=str(files[2]),sheet='Materials',edits=material_edits),ensure_ascii=False,indent=2),encoding='utf-8')
    folder=PROJECT/'experiments/data/hospital58_half_seed42';inventory=PROJECT/'experiments/closed_loop_20261026/data_inventory.csv'
    rows=list(csv.DictReader(inventory.open(encoding='utf-8-sig')));counts={k:sum(x['split']==k for x in rows) for k in ['train','valid','test']}
    selected=[Path(x.replace('\\','/')).name for x in (folder/'train.txt').read_text('utf-8-sig').splitlines() if x.strip()]
    names=[Path(x['image'].replace('\\','/')).name for x in rows if x['split']=='train']
    assert len(selected)==1546 and set(selected)==set(names)
    source_files=[inventory,folder/'train.txt',folder/'data.yaml',folder/'manifest.json',PROJECT/'experiments/runs/matched_detection/20261020_115646/B0_half/args.yaml',PROJECT/'experiments/closed_loop_20261026/audit_details.json']
    hashes=[dict(path=p.relative_to(PROJECT).as_posix(),sha256=sha(p)) for p in source_files]
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    receipt=dict(local_record_snapshot_sha256=signature,inventory_images=len(rows),inventory_counts=counts,selected_training_names=1546,selected_list_matches_inventory=True,files=hashes,source_image_rehash_executed=False,upstream_numbered_release=None,
      manifest_conflict=dict(field='B0_training_data',retained_value=json.loads((folder/'manifest.json').read_text('utf-8'))['B0_training_data'],interpretation='Historical manifest prose refers to a full-pool reference. The manuscript-selected B0_half run is identified by its own args.yaml, archived model audit and original Table 3, which identify the 1546-image subset. Preserve the historical manifest and this discrepancy rather than overwriting source provenance.'),
      remaining='Full 3091-image pool membership and original image pixels are not present in this analysed inventory. Perceptual near-duplicate scanning and upstream release identification are not established by the inventory hashes.')
    (OUT/'dataset_snapshot_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    validation_inputs(rows)
    print(json.dumps(dict(cpu=cpu['Name'],local_configured_model=model,selected_images=1546,inventory_images=len(rows)),ensure_ascii=False))

if __name__=='__main__':main()
