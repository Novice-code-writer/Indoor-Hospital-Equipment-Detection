"""Final preservation and reference checks for the scoped JoVE consolidation."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from copy import deepcopy
import io,re
from lxml import etree as E
from docx import Document
from openpyxl import load_workbook
from dataset_reliability import load,dump,read,write,sha
from organize_jove_manuscript import REC,SUB,TMP,MP,RP,BASE,PACKAGE,PROJECT

def main():
    checks=[]
    def ck(name,v):checks.append(dict(name=name,passed=bool(v)));assert v,name
    v=load(REC/'word_revision.json');old=Document(io.BytesIO((TMP/'before_manuscript.bin').read_bytes()));d=Document(MP)
    def canonical(node):
        e=deepcopy(node);E.cleanup_namespaces(e);return E.tostring(e,method='c14n',exclusive=True)
    oldmain=[canonical(x) for p in old.paragraphs[:168] for x in p._p.xpath('.//m:oMath')]
    ck('all 28 main native math objects retained exactly',oldmain==[canonical(x) for x in d._element.xpath('.//m:oMath')])
    ck('four formula labels retained',[x.text for x in d._element.xpath('.//m:t') if re.fullmatch(r'（[1-4]）',x.text or '')]==['（1）','（2）','（3）','（4）'])
    refi=next(i for i,p in enumerate(d.paragraphs) if p.text=='REFERENCES')
    ck('49 bibliography entries unchanged',[p.text for p in d.paragraphs[refi+1:]]==[p.text for p in old.paragraphs[119:168]])
    refs=[]
    for p in d.paragraphs[:refi]:
        for r in p.runs:
            if r.font.superscript:
                for token in re.findall(r'\d+(?:[–-]\d+)?',r.text):
                    a=re.split('[–-]',token);refs.extend(range(int(a[0]),int(a[-1])+1))
    ck('citation sequence 1 through 49',refs==list(range(1,50)))
    ck('no embedded table or figure objects',len(d.tables)==0 and len(d.inline_shapes)==0)
    ck('no old appended S sections remain',not any('Supplementary Section' in p.text for p in d.paragraphs))
    ck('14 independent Excel tables',len(list(SUB.rglob('*.xlsx')))==14)
    ck('seven independent figure files',len(list(SUB.rglob('*.png')))==7)
    a=next(i for i,p in enumerate(d.paragraphs) if p.text=='DISCUSSION');b=next(i for i,p in enumerate(d.paragraphs) if p.text=='ACKNOWLEDGMENTS')
    ck('five discussion paragraphs',len([p for p in d.paragraphs[a+1:b] if p.text])==5)
    ck('six filming candidate steps highlighted',len(v['filming_highlight_steps'])==6)
    with ZipFile(REC/'appendix_archive.zip') as z:
        ck('appendix ZIP valid',z.testzip() is None);root=E.fromstring(z.read('removed_content.xml'));ns=old._element.nsmap
        ck('46 removed math objects archived exactly',[canonical(x) for p in old.paragraphs[168:] for x in p._p.xpath('.//m:oMath')]==[canonical(x) for x in root.xpath('.//m:oMath',namespaces=ns)])
        ck('38 old tables archived exactly',[canonical(t._tbl) for t in old.tables]==[canonical(x) for x in root.xpath('./w:tbl',namespaces=ns)])
        with ZipFile(io.BytesIO((TMP/'before_manuscript.bin').read_bytes())) as original:
            media=[n for n in original.namelist() if n.startswith('word/media/') and not n.endswith('/')]
            ck('all old media retained byte for byte',all(original.read(n)==z.read(n[5:]) for n in media))
    ck('material workbook unchanged',sha(BASE/'翟博明JoVE_Materials.xlsx')==v['original_hashes']['materials'])
    ck('old table2 CSV retained',read(PROJECT/'data/paper_tables/table_03.csv')[0]['B0-full']=='1546')
    ck('new table2 metadata follows manuscript',load_workbook(SUB/'main_tables/Table_2.xlsx').active['B2'].value==3091)
    ck('14 spreadsheet checks passed',load(REC/'spreadsheet_checks.json')['passed'])
    oldr=Document(io.BytesIO((TMP/'before_review.bin').read_bytes()));newr=Document(RP);mapping={x['index']:x['after'] for x in v['review_changes']}
    ck('reviewer comments and unrelated replies unchanged',[mapping.get(i,p.text) for i,p in enumerate(oldr.paragraphs)]==[p.text for p in newr.paragraphs])
    for p in [MP,RP]:
        with ZipFile(p) as z:
            ck(p.name+' ZIP valid',z.testzip() is None)
            for n in z.namelist():
                if n.endswith('.xml'):E.fromstring(z.read(n))
            ck(p.name+' XML valid',True)
    ck('current Word hashes verified',sha(MP)==v['revised_hashes']['manuscript'] and sha(RP)==v['revised_hashes']['review'])
    manifest=[dict(path=p.relative_to(SUB).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(SUB.rglob('*')) if p.is_file() and p.name!='file_manifest.csv'];write(SUB/'file_manifest.csv',manifest)
    bundle=PROJECT/'JoVE_supporting_files.zip'
    with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
        for p in sorted(SUB.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(SUB).as_posix())
    with ZipFile(bundle) as z:ck('supporting bundle valid without Word copies',z.testzip() is None and all(not n.lower().endswith('.docx') for n in z.namelist()))
    dump(REC/'final_checks.json',dict(passed=True,checks=checks,manuscript_pages_before=65,manuscript_pages_after=17,review_pages_after=16,protocol_pages=6,discussion_paragraphs=5,render=dict(all_page_contacts_inspected=True,math_and_changed_sections_fullsize=True,last_two_pages_checked=True),supporting_bundle=dict(path=str(bundle),sha256=sha(bundle)),retained_status='scientific evidence and source-permission gaps remain as stated in replies'))
    mf=PACKAGE/'records/file_manifest.csv';cut=mf.stat().st_mtime;previous={x['path']:x for x in read(mf)};rows=[]
    for p in sorted(PACKAGE.rglob('*')):
        if not p.is_file() or p==mf:continue
        rel=p.relative_to(PACKAGE).as_posix();st=p.stat();prior=previous.get(rel)
        digest=prior['sha256'] if prior and int(prior['bytes'])==st.st_size and st.st_mtime<=cut else sha(p)
        rows.append(dict(path=rel,bytes=st.st_size,sha256=digest))
    write(mf,rows);print(len(checks),'preservation and format checks passed;',bundle.stat().st_size,'bundle bytes')

if __name__=='__main__':main()
