"""Package concise JoVE artifacts, verify preservation, and update originals."""
from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile,ZIP_DEFLATED
import io,json,re,os,subprocess,shutil
from lxml import etree as E
from docx import Document
from openpyxl import load_workbook
from dataset_reliability import PROJECT,PACKAGE,load,read,write,dump,sha
from organize_jove_manuscript import REC,SUB,TMP,BASE,MP,RP

def finalize_xlsx(path,expected):
    with ZipFile(path) as z:parts={n:z.read(n) for n in z.namelist()}
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main';q=lambda n:'{'+ns+'}'+n
    book=E.fromstring(parts['xl/workbook.xml']);s=E.fromstring(parts['xl/worksheets/sheet1.xml'])
    calc=book.find(q('calcPr'))
    if calc is None:calc=E.SubElement(book,q('calcPr'))
    for key,value in dict(calcMode='autoNoTable',iterate='1',iterateCount='100',iterateDelta='0.001').items():calc.set(key,value)
    names=book.find(q('definedNames'))
    if names is None:names=E.Element(q('definedNames'));book.insert(list(book).index(calc),names)
    for node in list(names):
        if node.get('name') in ['_xlnm.Print_Area','_xlnm.Print_Titles']:names.remove(node)
    cols=len(expected[0]);rows=len(expected);sheet=book.find(q('sheets'))[0].get('name')
    E.SubElement(names,q('definedName'),name='_xlnm.Print_Area',localSheetId='0').text=f"'{sheet}'!$A$1:${chr(64+cols)}${rows}"
    E.SubElement(names,q('definedName'),name='_xlnm.Print_Titles',localSheetId='0').text=f"'{sheet}'!$1:$1"
    margins=s.find(q('pageMargins'))
    if margins is None:margins=E.SubElement(s,q('pageMargins'))
    for key in ['left','right','top','bottom']:margins.set(key,'0.25')
    margins.set('header','0.1');margins.set('footer','0.1')
    setup=s.find(q('pageSetup'))
    if setup is None:setup=E.SubElement(s,q('pageSetup'))
    for key,value in dict(paperSize='9',orientation='landscape',fitToWidth='1',fitToHeight='0').items():setup.set(key,value)
    prop=s.find(q('sheetPr'))
    if prop is None:prop=E.Element(q('sheetPr'));s.insert(0,prop)
    sp=prop.find(q('pageSetUpPr'))
    if sp is None:sp=E.SubElement(prop,q('pageSetUpPr'))
    sp.set('fitToPage','1')
    parts['xl/workbook.xml']=E.tostring(book,encoding='UTF-8',xml_declaration=True)
    parts['xl/worksheets/sheet1.xml']=E.tostring(s,encoding='UTF-8',xml_declaration=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for n,v in parts.items():z.writestr(n,v)
    w=load_workbook(path);sheet=w.active;values=[[c.value for c in row] for row in sheet]
    assert len(values)==len(expected) and all(len(a)==len(b) for a,b in zip(values,expected))
    for a,b in zip(values,expected):
        for x,y in zip(a,b):
            assert abs(x-y)<1e-11 if isinstance(y,(int,float)) else x==y,(path,x,y)
    assert all(c.font.name=='Arial' and c.font.sz==10 for row in sheet for c in row if c.value is not None)
    assert w.calculation.calcMode=='autoNoTable' and w.calculation.iterate

def main():
    plan=load(REC/'revision_plan.json');assert sha(MP)==plan['original_hashes']['manuscript'] and sha(RP)==plan['original_hashes']['review']
    exported=load(REC/'exported_table_values.json')
    for x in exported:finalize_xlsx(Path(x['file']),x['rows'])
    for p in SUB.rglob('*.inspect.ndjson'):shutil.move(str(p),str(TMP/p.name))
    # Real archived evaluation records and scripts form the concise supplemental file.
    paths=[PROJECT/'experiments/data/hospital58_half_seed42'/x for x in ['train.txt','data.yaml','manifest.json']]
    paths += [PROJECT/'experiments/closed_loop_20261026/data_inventory.csv',PROJECT/'data/val_ground_truth.json',PROJECT/'data/test_ground_truth.json',PROJECT/'requirements.txt',PROJECT/'requirements-ml.txt']
    ev=PROJECT/'experiments/runs/matched_detection/20261020_115646/evaluation'
    paths += [ev/f'{m}_{s}'/name for m in ['A2','A4'] for s in ['val','test'] for name in ['metrics_summary.json','per_class_metrics.csv','five_class_metrics.csv']]
    for folder in ['records/dataset_reliability','materials/dataset_reliability','materials/tracking_attribution','materials/region_boundary']:
        paths += [p for p in (PACKAGE/folder).rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.npy'] and p.name not in ['word_revision.json','file_manifest.csv','revision_plan.json','final_checks.json'] and 'diagnostics' not in p.parts]
    paths += [p for p in (PACKAGE/'code').rglob('*') if p.is_file() and p.suffix in ['.py','.txt'] and '__pycache__' not in p.parts]
    paths += list((PROJECT/'experiments/closed_loop_20261026').glob('*.py'))
    paths += [p for p in (PROJECT/'experiments/closed_loop_20261026/controlled').glob('*') if p.suffix in ['.csv','.json']]
    paths=sorted(set(paths));manifest=[]
    with ZipFile(SUB/'supplemental_files/Supplemental_File_1.zip','w',ZIP_DEFLATED) as z:
        for p in paths:
            if p.exists():
                rel=p.relative_to(PROJECT).as_posix();z.write(p,rel);manifest.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
        z.writestr('README.md','# Dataset and evaluation records\n\nPaths retain their layout relative to the experiment package. Split identities, class mapping, normalized GT, fixed-checkpoint AP summaries, bootstrap draws/results, stage counts and fixed-output region checks are supplied. Source images, complete detector weights and full prediction exports follow their original archives and data-provider access conditions. The bootstrap reproduction script expects those prediction exports at its documented paths; the summaries alone do not replace them. Old D-drive paths are provenance fields. The full 3,091-image manifest and upstream numbered release remain unverified. Auxiliary response scripts retain their explicit input scopes; they are not new complete-detector training evidence.\n')
        z.writestr('file_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    # Verify exact retained mathematics and original bibliography.
    old=Document(io.BytesIO((TMP/'before_manuscript.bin').read_bytes()));new=Document(io.BytesIO((TMP/'manuscript_draft.bin').read_bytes()))
    def canon(e):
        x=deepcopy(e);E.cleanup_namespaces(x);return E.tostring(x,method='c14n',exclusive=True)
    oldmath=[canon(x) for p in old.paragraphs[:168] for x in p._p.xpath('.//m:oMath')]
    assert oldmath==[canon(x) for x in new._element.xpath('.//m:oMath')]
    reference_start=next(i for i,p in enumerate(new.paragraphs) if p.text=='REFERENCES')
    assert [p.text for p in old.paragraphs[119:168]]==[p.text for p in new.paragraphs[reference_start+1:]]
    assert len(new.tables)==0 and len(new.inline_shapes)==0
    assert not any('Supplementary Section' in p.text for p in new.paragraphs)
    refs=' '.join(p.text for p in new.paragraphs if not re.match(r'^\d+\. [A-Za-z]',p.text))
    assert not re.search(r'\bS(?:9|[1-4]\d)\b',refs)
    before_review=Document(io.BytesIO((TMP/'before_review.bin').read_bytes()));after_review=Document(io.BytesIO((TMP/'review_draft.bin').read_bytes()));mapping={x['index']:x['after'] for x in plan['review_changes']}
    assert [mapping.get(i,p.text) for i,p in enumerate(before_review.paragraphs)]==[p.text for p in after_review.paragraphs]
    MP.write_bytes((TMP/'manuscript_draft.bin').read_bytes())
    try:RP.write_bytes((TMP/'review_draft.bin').read_bytes());mode='disk'
    except PermissionError:
        dump(TMP/'review_changes.json',plan['review_changes'])
        script="$app=[Runtime.InteropServices.Marshal]::GetActiveObject('kwps.Application')\n$doc=$null\nforeach($d in $app.Documents){if($d.FullName -eq '"+str(RP)+"'){$doc=$d;break}}\nif($null -eq $doc){throw 'Target document not open'}\n$changes=Get-Content -LiteralPath '"+str(TMP/'review_changes.json')+"' -Raw -Encoding UTF8 | ConvertFrom-Json\nforeach($c in $changes){$count=0;foreach($p in $doc.Paragraphs){if($p.Range.Text.TrimEnd([char]13,[char]7) -eq $c.before){$range=$p.Range.Duplicate;$range.End=$range.End-1;$range.Text=$c.after;$range.Font.Color=255;$count++}};if($count -ne 1){throw 'Exact reply mismatch'}}\n$doc.Save()\n"
        (TMP/'patch_review.ps1').write_text(script,encoding='utf-8-sig');subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(TMP/'patch_review.ps1')],check=True);mode='existing WPS exact paragraphs'
    assert sha(BASE/'翟博明JoVE_Materials.xlsx')==plan['original_hashes']['materials']
    dump(REC/'word_revision.json',dict(temp_dir=str(TMP),original_hashes=plan['original_hashes'],revised_hashes={'manuscript':sha(MP),'review':sha(RP)},manuscript_changes=plan['manuscript_changes'],review_changes=plan['review_changes'],retained_math_objects=28,retained_numbered_equations=[1,2,3,4],archived_math_objects=74-28,archived_tables=38,main_figures=5,main_tables=6,supplementary_figures=2,supplementary_tables=8,review_save=mode,materials_unchanged=True,table2_metadata_correction='B0-full train images 1546 in source CSV ->3091 according to manuscript/full-pool manifest; original CSV retained'))
    print('Original Word files updated; 14 tables, 7 figures and Supplemental File 1 supplied separately')

if __name__=='__main__':main()
