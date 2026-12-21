"""Prepare scoped source/metadata corrections; never alter result measurements."""
from pathlib import Path
import csv, hashlib, json, shutil, zipfile
from lxml import etree as E
from experiments.scripts.shared.revision_paths import PROJECT, BASE, RECORDS

OUT=RECORDS/'source_completion_20261218'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def txt(p):return ''.join(p.xpath('.//w:t/text()',namespaces=NS))

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    mp=next(BASE.glob('*manuscript.docx'));rp=next(BASE.glob('*12.19*.docx'))
    mat=next(BASE.glob('*Materials.xlsx'));fig=BASE/'翟博明 图表'
    files=[mp,rp,mat,fig/'Table 5.xlsx',fig/'Table 13.xlsx',PROJECT/'jove_submission/main_tables/Table_2.xlsx']
    manifest=[]
    for n,f in enumerate(files):
        backup=OUT/f'before_{n}{f.suffix}'
        if not backup.exists():shutil.copy2(f,backup)
        manifest.append(dict(path=str(f),backup=str(backup),before_sha256=sha(backup)))
    (OUT/'before.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    tasks=list(csv.DictReader((PROJECT/'data/paper_tables/table_05.csv').open(encoding='utf-8-sig')))
    links={
    2:('8.3.0 (Ultralytics)','https://github.com/ultralytics/ultralytics/tree/v8.3.0/ultralytics/trackers'),
    4:('11.7','https://developer.nvidia.com/cuda-11-7-0-download-archive'),
    5:('Version not recorded','https://www.drawio.com/'),
    6:('Model not recorded','https://chatgpt.com/'),
    7:('0.5.11','https://pypi.org/project/lapx/0.5.11/'),
    8:('3.9.2 (base)','https://matplotlib.org/'),
    9:('1.26.4 (base)','https://numpy.org/'),
    10:('GeForce MX330','https://www.nvidia.com/en-us/geforce/gaming-laptops/mx330/'),
    11:('4.10.0.84','https://pypi.org/project/opencv-python/4.10.0.84/'),
    12:('OpenRoboCare','https://emprise.cs.cornell.edu/robo-care/'),
    13:('2.2.3','https://pandas.pydata.org/'),
    14:('patients-equipment-in-hospital-qxcib','https://universe.roboflow.com/setlabs/patients-equipment-in-hospital-qxcib'),
    15:('10.4.0','https://pillow.readthedocs.io/'),
    16:('6.0.0','https://pypi.org/project/psutil/6.0.0/'),
    17:('See environment record','https://www.python.org/'),
    18:('2.0.1+cu117','https://pytorch.org/get-started/previous-versions/'),
    19:('1.13.1 (base)','https://scipy.org/'),
    20:('0.13.2','https://seaborn.pydata.org/'),
    21:('0.15.2','https://pytorch.org/get-started/previous-versions/'),
    22:('12c8791 (commit)','https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a'),
    23:('8.3.0','https://github.com/ultralytics/ultralytics/tree/v8.3.0')}
    plans=[dict(path=str(files[3]),range='D3:I13',sheet='Sheet1',edits=[dict(cell=f'F{i+8}',value=row['Source task'],format='@') for i,row in enumerate(tasks[3:])]),
           dict(path=str(files[4]),range='D3:L9',sheet='Sheet1',edits=[dict(cell='G8',value=21.30,format='0.00')]),
           dict(path=str(files[5]),range='A1:D16',sheet='Table_2',edits=[dict(cell='B2',value=1546,format='0')]),
           dict(path=str(mat),range='A1:D23',sheet='Materials',edits=[dict(cell=f'C{row}',value=value,url=url,format='@') for row,(value,url) in links.items()])]
    (OUT/'spreadsheet_plan.json').write_text(json.dumps(plans,ensure_ascii=False,indent=2),encoding='utf-8')
    audit=json.loads((PROJECT/'experiments/closed_loop_20261026/audit_details.json').read_text('utf-8-sig'))
    assert audit['counts']['train']['images']==1546
    assert 'hospital58_half_seed42' in (PROJECT/'experiments/runs/matched_detection/20261020_115646/B0_half/args.yaml').read_text('utf-8-sig')
    provenance={
      'checked_on':'2026-12-18','training_images_each':1546,'historical_display_label':'B0-full','archived_run_name':'B0_half',
      'training_sources':['data/paper_tables/table_03.csv','experiments/closed_loop_20261026/audit_details.json','experiments/runs/matched_detection/20261020_115646/B0_half/args.yaml'],
      'roboflow':{'url':links[14][1],'published_images':4415,'published_classes':58,'license':'CC BY 4.0','version_number':None,'note':'Public page has zero available version entries; this is a version count, not release v0. Historical downloaded release remains unidentified.'},
      'openrobocare':{'url':links[12][1],'license_source':'https://emprise.cs.cornell.edu/robo-care/docs/download.html','registry':'https://registry.opendata.aws/open-robo-care/','license_label':'BSD-3-Clause','additional_terms':'Research/education only; attribution; privacy and no re-identification; redistribution requires permission. Figure-specific publication permission has not been obtained by this workflow.'},
      'original_method_sources':[
       {'name':'ByteTrack','doi':'10.1007/978-3-031-20047-2_1','type':'ECCV 2022 chapter','url':'https://github.com/FoundationVision/ByteTrack'},
       {'name':'HOTA','doi':'10.1007/s11263-020-01375-2','type':'International Journal of Computer Vision 129, 548–578 (2021)','url':'https://link.springer.com/article/10.1007/s11263-020-01375-2'},
       {'name':'TrackEval','type':'software','url':links[22][1]}],
      'reference_scope':'Original algorithm/data/software records are retained as provenance. Conference/older/software sources are not relabelled as recent journal articles to satisfy the manuscript reference policy.',
      'unchanged':'All detection/tracking/runtime measurements and figure content.'}
    (OUT/'source_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared six-file backup and four targeted workbook plans.')

if __name__=='__main__':prepare()
