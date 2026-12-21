"""Shared CSV/JSON writers and table descriptors."""
from pathlib import Path
import csv,json

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def panel(label,headers,rows,notes):
    formats=['@' if any(isinstance(r[i],str) for r in rows) else '0' if all(float(r[i]).is_integer() for r in rows) else '0.00' for i in range(len(headers))]
    return dict(label=label,headers=headers,rows=rows,notes=notes,formats=formats)

def descriptor(number,title,panels):
    return dict(n=number,title=f'Table {number}. {title}',filename=f'Table {number}.xlsx',panels=panels)
