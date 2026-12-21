"""Preserve reported endpoints and calculate component-allocation sensitivity."""
from pathlib import Path
import csv,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
REC=ROOT/'records/component_path';MAT=ROOT/'materials/component_path'
METRICS=['Precision','Recall','mAP50','mAP50-95']
STAGES=['B0-full','P2-only','A2','A2+attention','A4']
MASKS=[[0,0,0,0],[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,1,1]]

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    REC.mkdir(parents=True,exist_ok=True)
    src=ROOT.parent/'data/paper_tables/table_06.csv';raw=src.read_bytes()
    (REC/'submitted_table6.csv').write_bytes(raw)
    with src.open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
    write(MAT/'tables/E1_configuration_path.csv',[dict(configuration=s,**dict(zip(['P2','fusion','attention','area_loss'],m))) for s,m in zip(STAGES,MASKS)])
    inputs=[dict(case_id=f'a{a:.2f}_b{b:.2f}',alpha=a,beta=b) for a in [-.5,0,.25,.5,.75,1,1.5] for b in [-.5,0,.25,.5,.75,1,1.5]]
    write(REC/'allocation_inputs.csv',inputs)
    values=[];deltas=[]
    for split in ['VAL','TEST']:
        r={x['Model']:x for x in data if x['Split']==split}
        for case in inputs:
            states={}
            for metric in METRICS:
                x,y,z=[float(r[s][metric]) for s in ['B0-full','A2','A4']]
                v=[x,x+case['alpha']*(y-x),y,y+case['beta']*(z-y),z]
                states[metric]=v
                assert abs((v[1]-v[0])+(v[2]-v[1])-(y-x))<1e-10
                assert abs((v[3]-v[2])+(v[4]-v[3])-(z-y))<1e-10
            for i,stage in enumerate(STAGES):
                values.append(dict(**case,split=split,configuration=stage,**{k:states[k][i] for k in METRICS}))
            for i,component in enumerate(['P2','fusion','attention','area_loss']):
                deltas.append(dict(**case,split=split,component=component,**{k+'_delta_pp':states[k][i+1]-states[k][i] for k in METRICS}))
    write(MAT/'tables/E2_allocation_values.csv',values)
    write(MAT/'tables/E3_adjacent_differences.csv',deltas)
    central=[r for r in values if r['alpha']==.5 and r['beta']==.5]
    write(MAT/'tables/E4_central_path.csv',central)
    checks={'source_sha256':hashlib.sha256(raw).hexdigest(),'cases':len(inputs),'VAL_TEST_rows':len(values),
            'endpoint_values_preserved':True,'adjacent_differences_sum_to_endpoint_difference':True,
            'coefficient_cases_are_training_seeds':False,'complete_detector_ablation_executed':False}
    (REC/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    config={'path':STAGES,'coefficients':[-.5,0,.25,.5,.75,1,1.5],
        'P2_only':'B0 + alpha * (A2-B0)','A2_attention':'A2 + beta * (A4-A2)',
        'scope':'algebraic allocation; coefficients outside [0,1] allow opposing contributions',
        'metrics':'original maximum mean-F1 precision/recall and original AP; no new prediction evaluation',
        'full_detector_protocol':{'images':1546,'epochs':100,'seed':42,'batch':1,'input_px':640,
            'validation':'same checkpoint-selection rule','test':'one frozen independent split',
            'condition':'change one component along each adjacent edge; record exact attachment and channel adaptation'}}
    (REC/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
