"""Compute resource and weight-storage budgets."""
from experiments.scripts.shared.table_io import write,panel,descriptor

def build(records):
    REC=records;tables=[]
    def table(n,title,panels):tables.append(descriptor(n,title,panels))
    resources=[]
    for name,params,mac in [('B0-full',3200000,4.3e9),('A2',3650000,8.1e9),('A4',3670000,8.16e9)]:
     resources.append(dict(configuration=name,input_px=640,classes=58,parameters=params,MACs=mac,FLOPs=2*mac,FP32_MiB=params*4/2**20,FP16_MiB=params*2/2**20))
    write(REC/'resource_budget/assumed_budgets.csv',resources)
    table(24,'Computational Resource Budgets',[
     panel('', ['Configuration','Parameters (M)','Compute (GFLOPs)','FP32 weights (MiB)','FP16 weights (MiB)'],
     [[r['configuration'],r['parameters']/1e6,r['FLOPs']/1e9,r['FP32_MiB'],r['FP16_MiB']] for r in resources],
     ['Input: 640 × 640; 58 output classes; batch size: 1. One multiply–accumulate counts as two floating-point operations. Weight storage excludes activations and runtime allocations.'])])
    
    return tables[0]
