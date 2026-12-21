"""Fetch primary bibliographic records without modifying manuscript results."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from urllib.parse import quote
import json,re,time,threading
from lxml import etree as E
from experiments.scripts.shared.revision_paths import BASE,RECORDS
import zipfile
OUT=RECORDS/'completion_20261218'
NEW={'efficientdet':'10.1109/CVPR42600.2020.01079','cbam':'10.1007/978-3-030-01234-2_1','bytetrack':'10.1007/978-3-031-20047-2_1','hota':'10.1007/s11263-020-01375-2','openrobocare':'10.1109/IROS60139.2025.11247516'}
lock=threading.Lock();last=[0.]
def fetch(item):
    key,doi=item;out=OUT/'crossref'/f'{key}.json'
    if out.exists():return key,'cached'
    with lock:
        time.sleep(max(0,1.25-(time.monotonic()-last[0])));last[0]=time.monotonic()
    url='https://api.crossref.org/works/'+quote(doi,safe='')
    try:
        req=Request(url,headers={'User-Agent':'JoVE-Reference-Verification/1.0','Accept':'application/json'})
        with urlopen(req,timeout=25) as res:payload=json.load(res)
        out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        return key,'ok'
    except Exception as exc:return key,str(exc)
def main():
    (OUT/'crossref').mkdir(parents=True,exist_ok=True)
    f=next(BASE.glob('*manuscript.docx'))
    with zipfile.ZipFile(f) as z:r=E.fromstring(z.read('word/document.xml'))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    paras=r.xpath('/w:document/w:body/w:p',namespaces=ns)
    records=[];items=[]
    for i,p in enumerate(paras):
        t=''.join(p.xpath('.//w:t/text()',namespaces=ns));m=re.match(r'^(\d+)\. (.+)',t)
        if i<127 or not m:continue
        doi=re.search(r'(?i)doi:\s*(\S+)',t)
        rec=dict(old_number=int(m[1]),paragraph=i,text=t,doi=doi[1].rstrip('.') if doi else None);records.append(rec)
        if rec['doi']:items.append((f'old_{int(m[1]):02}',rec['doi']))
    assert len(records)==49
    items+=list(NEW.items())
    (OUT/'original_references.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    with ThreadPoolExecutor(max_workers=4) as executor:status=list(executor.map(fetch,items))
    (OUT/'fetch_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
