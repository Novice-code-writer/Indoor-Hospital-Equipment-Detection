"""Verify existing exports without changing any Excel workbook."""
import csv,hashlib,json,math
from pathlib import Path
from openpyxl import load_workbook
from experiments.scripts.shared.revision_paths import PACKAGE,FIGURES,PROJECT,WORKFLOW_RECORDS,RECORDS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def protected_files():
    from experiments.scripts.shared.revision_paths import BASE
    return sorted(set(list(FIGURES.glob('*.xlsx'))+list(FIGURES.glob('*.jpg'))+list(BASE.glob('*.docx'))+list(BASE.glob('*.xlsx'))))
def snapshot():return {str(p):sha(p) for p in protected_files()}
def equal(a,b):
    if isinstance(b,(int,float)):return isinstance(a,(int,float)) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10)
    return a==b
def verify_all():
    results=[]
    pairs=[('table_payload.json','table_consolidation_20261217/layout.json'),('completion_payload.json','supplementary_completion_20261217/layout.json')]
    for payload_name,layout_path in pairs:
        tables=json.loads((PACKAGE/'materials'/payload_name).read_text('utf-8'))['tables']
        layouts={row['file']:row for row in json.loads((RECORDS/layout_path).read_text('utf-8'))}
        for t in tables:
            file=FIGURES/t['filename'];wb=load_workbook(file,data_only=True);ws=wb['Table '+str(t['n'])]
            layout=layouts[t['filename']]
            copy_wb=load_workbook(PACKAGE/'materials/excel'/t['filename'],data_only=True)
            copy_ws=copy_wb[ws.title]
            assert len(t['panels'])==len(layout['panels']),file
            cells=0
            for i,(panel,position) in enumerate(zip(t['panels'],layout['panels'])):
                path=PACKAGE/f"materials/tables/Table_{t['n']}_{chr(65+i)}.csv"
                with path.open(encoding='utf-8-sig',newline='') as f:data=list(csv.reader(f))
                assert data[0]==panel['headers'] and len(data)==1+len(panel['rows']),path
                assert [ws.cell(position['start'],j+2).value for j in range(len(panel['headers']))]==panel['headers'],file
                for r,row in enumerate(panel['rows']):
                    assert len(data[r+1])==len(row)
                    for c,value in enumerate(row):
                        raw=data[r+1][c]
                        csv_value=float(raw) if isinstance(value,(int,float)) else raw
                        assert equal(csv_value,value),(path,r,c,raw,value)
                        saved=ws.cell(position['start']+1+r,c+2).value
                        assert equal(saved,value),(file,r,c,saved,value)
                        copied=copy_ws.cell(position['start']+1+r,c+2).value
                        assert equal(copied,value),('Excel copy',file,r,c,copied,value)
                        cells+=1
            results.append(dict(table=t['n'],panels=len(t['panels']),verified_value_cells=cells))
            wb.close();copy_wb.close()
    assert [r['table'] for r in results]==list(range(14,27))
    # Independent arithmetic checks for assumptions and counts.
    root=RECORDS/'supplementary_completion_20261217'
    with (root/'resource_budget/assumed_budgets.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            assert float(r['FLOPs'])==2*float(r['MACs'])
            assert float(r['FP32_MiB'])==float(r['parameters'])*4/2**20
            assert float(r['FP16_MiB'])==float(r['parameters'])*2/2**20
    for model in ['B0-full','A2','A4']:
        m=json.loads((root/f'video_evaluation/{model}_metrics.json').read_text('utf-8'))
        assert m['matched_GT_boxes']+m['FN']==m['GT_boxes']==2104
        assert m['correct_switches']<=m['GT_switches'] and m['correct_switches']<=m['predicted_switches']
    result=dict(passed=True,tables=results,original_table_count=13,supplementary_table_count=13,excel_files_checked=13,
                verification='CSV/payload/saved-XLSX and copy value equality; independent count and resource arithmetic',
                full_detector_training_executed=False,hardware_benchmark_executed=False)
    WORKFLOW_RECORDS.mkdir(parents=True,exist_ok=True)
    (WORKFLOW_RECORDS/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
