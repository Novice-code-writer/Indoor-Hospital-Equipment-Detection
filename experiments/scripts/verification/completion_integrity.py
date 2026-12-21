"""Verify citation order, scoped edits and immutable experimental content."""
from copy import deepcopy
from pathlib import Path
import argparse,json,re,zipfile
from lxml import etree as E
import openpyxl
from experiments.scripts.documentation.reference_sources import OUT
from experiments.scripts.documentation.complete_source_metadata import W,NS,txt,sha
from experiments.scripts.documentation.apply_final_completion import ids

def document(path):
    with zipfile.ZipFile(path) as z:return E.fromstring(z.read('word/document.xml'))
def plain(p):
    p=deepcopy(p)
    for r in p.xpath('.//w:r[w:rPr/w:vertAlign[@w:val="superscript"]]',namespaces=NS):r.getparent().remove(r)
    return txt(p)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--visual-reviewed',action='store_true');args=parser.parse_args()
    audit=json.loads((OUT/'change_audit.json').read_text('utf-8'))
    for item in audit['files']:
        assert sha(item['path'])==item['after_sha256']
        assert sha(item['backup'])==item['before_sha256']
    mp,rp,mat=audit['files']
    root=document(mp['path']);old=document(mp['backup']);ps=root.xpath('/w:document/w:body/w:p',namespaces=NS);previous=old.xpath('/w:document/w:body/w:p',namespaces=NS)
    assert len(ps)==183 and len(previous)==176
    seq=[]
    for p in ps[:126]:
        for r in p.xpath('.//w:r[w:rPr/w:vertAlign[@w:val="superscript"]]',namespaces=NS):
            t=txt(r)
            if t=='*':continue
            group=ids(t);assert len(group)<=3;seq+=group
    assert seq==list(range(1,57))
    assert [int(re.match(r'^(\d+)\.',txt(p))[1]) for p in ps[127:]]==list(range(1,57))
    for i in range(126):
        if i in [20,27,29]:continue
        assert plain(ps[i])==plain(previous[i]),('Experimental/body content changed',i)
    mathns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    assert [E.tostring(x) for x in root.xpath('//m:oMath',namespaces=mathns)]==[E.tostring(x) for x in old.xpath('//m:oMath',namespaces=mathns)]
    reftext='\n'.join(txt(p) for p in ps[127:]);assert 'et al..' not in reftext
    dois=re.findall(r'(?i)doi:\s*(\S+)',reftext);assert len(dois)==53 and len({d.rstrip('.').lower() for d in dois})==53
    for item in [mp,rp]:
        with zipfile.ZipFile(item['path']) as current,zipfile.ZipFile(item['backup']) as oldzip:
            assert current.namelist()==oldzip.namelist()
            assert all(current.read(k)==oldzip.read(k) for k in current.namelist() if k!='word/document.xml')
    rr=document(rp['path']).xpath('/w:document/w:body/w:p',namespaces=NS);ro=document(rp['backup']).xpath('/w:document/w:body/w:p',namespaces=NS)
    changed={v['paragraph'] for v in audit['review_changes']};assert len(rr)==len(ro)==205
    assert all(E.tostring(p)==E.tostring(ro[i]) for i,p in enumerate(rr) if i not in changed)
    for i in changed:
        for r in rr[i].xpath('.//w:r',namespaces=NS):assert r.find('{'+W+'}rPr/{'+W+'}color').get('{'+W+'}val')=='FF0000'
    a=openpyxl.load_workbook(mat['backup']);b=openpyxl.load_workbook(mat['path']);allowed={x['cell'] for x in audit['material_changes']}
    for sheet in a:
        for row in sheet:
            for c in row:
                if c.coordinate not in allowed:assert c.value==b[sheet.title][c.coordinate].value
    assert b.active['C3'].value=='Intel Core i5-4590'
    assert b.active['C6'].value=='gpt-6.1-sol'
    assert 'not recorded' not in b.active['D5'].value.lower()
    import pypdfium2 as pdf
    report=dict(passed=True,reference_count=56,unique_doi_count=53,body_citation_order_and_uniqueness=True,comments_and_questions_unchanged=True,experimental_body_and_formulas_unchanged=True,all_other_docx_parts_unchanged=True,material_cells_changed=len(allowed),manuscript_pages=len(pdf.PdfDocument(OUT/'manuscript_final.pdf')),review_pages=len(pdf.PdfDocument(OUT/'final_1.pdf')),all_pages_visually_reviewed=args.visual_reviewed,doi_uploaded=False)
    (OUT/'final_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
