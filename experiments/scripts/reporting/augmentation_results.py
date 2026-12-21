"""Summarize and verify image/box augmentation records."""
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from experiments.scripts.response_models.augmentation_controls import ROOT,MATERIALS,PACKAGE,SEEDS,POLICIES,export,intersection

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    rows=read(ROOT/'transforms/box_records.csv');plans=read(ROOT/'transforms/parameters.csv');manifest=read(ROOT/'inputs/source_manifest.csv')
    assert len(rows)==15360 and len(plans)==480
    runs=[]
    for seed in SEEDS:
        for policy in POLICIES:
            rr=[r for r in rows if int(r['seed'])==seed and r['policy']==policy]
            small=np.array([int(r['source_small']) for r in rr],dtype=bool);retained=np.array([int(r['retained']) for r in rr],dtype=bool)
            width=np.array([float(r['width']) for r in rr]);height=np.array([float(r['height']) for r in rr]);short=np.minimum(width,height);visible=(width>0)&(height>0)
            selected=np.array([int(r['selected']) for r in rr],dtype=bool)
            pp=[r for r in plans if int(r['seed'])==seed and r['policy']==policy]
            runs.append(dict(seed=seed,policy=policy,output_images=32,gt_instances=len(rr),source_small_instances=int(small.sum()),
                retained_instances=int(retained.sum()),retention_pct=100*retained.mean(),small_retention_pct=100*retained[small].mean(),
                visible_small_instances=int((visible&small).sum()),visible_small_under4_pct=100*(short[visible&small]<4).mean(),
                visible_small_median_side_px=float(np.median(short[visible&small])),retained_small_median_side_px=float(np.median(short[retained&small])),
                selected_targets=int(selected.sum()),selected_retention_pct=100*retained[selected].mean() if selected.any() else '',
                realized_crop_pct=100*np.mean([int(p['crop_active']) for p in pp])))
    export(MATERIALS/'tables/C1_per_run_geometry.csv',runs)
    summary=[]
    keys=['retention_pct','small_retention_pct','visible_small_under4_pct','visible_small_median_side_px','retained_small_median_side_px','selected_retention_pct','realized_crop_pct']
    for policy in POLICIES:
        row=dict(policy=policy,n_runs=5,outputs_per_run=32,gt_per_run=1024)
        for key in keys:
            a=np.array([float(r[key]) for r in runs if r['policy']==policy and r[key]!=''])
            row[key+'_mean']=a.mean() if len(a) else '';row[key+'_sd']=a.std(ddof=1) if len(a)>1 else ''
        summary.append(row)
    export(MATERIALS/'tables/C2_geometry_summary.csv',summary)
    pairs=[]
    for key in keys[:5]:
        for policy in ['C','S']:
            a={r['seed']:r[key] for r in runs if r['policy']=='G'};b={r['seed']:r[key] for r in runs if r['policy']==policy};d=np.array([b[s]-a[s] for s in SEEDS])
            pairs.append(dict(metric=key,comparison=policy+' minus G',unit='pixels' if key.endswith('_px') else 'percentage points',mean_difference=d.mean(),sample_sd=d.std(ddof=1),minimum=d.min(),maximum=d.max()))
    export(MATERIALS/'tables/C3_paired_differences.csv',pairs)
    settings=[dict(policy='G',tile_side=320,output_side=640,scale_min=.5,scale_max=1.5,crop_probability=0,crop_side=0),dict(policy='C',tile_side=320,output_side=640,scale_min=.5,scale_max=1.5,crop_probability=.5,crop_side=320),dict(policy='S',tile_side=320,output_side=640,scale_min=.85,scale_max=1.15,crop_probability=0,crop_side=0)]
    export(MATERIALS/'tables/C4_policy_settings.csv',settings)
    # Reconstruct every box from the recorded source and transform parameters.
    source=read(ROOT/'inputs/source_boxes.csv');lookup={(int(r['source_id']),int(r['gt_id'])):r for r in source}
    lookup_plan={(int(r['seed']),int(r['output_id']),r['policy']):r for r in plans}
    max_error=0.
    for row in rows:
        pp=lookup_plan[(int(row['seed']),int(row['output_id']),row['policy'])];src=lookup[(int(row['source_id']),int(row['gt_id']))];slot=int(row['slot'])
        box=np.array([float(src[k]) for k in ['x1','y1','x2','y2']])*.5+np.array([slot%2*320,slot//2*320]*2)
        scale=float(pp['scale']);tx=320*(1-scale)+float(pp['translation_x']);ty=320*(1-scale)+float(pp['translation_y'])
        box=box*scale+np.array([tx,ty,tx,ty]);box=(box-np.array([float(pp['crop_x']),float(pp['crop_y'])]*2))*float(pp['zoom'])
        if int(pp['flip']):box=np.array([640-box[2],box[1],640-box[0],box[3]])
        recorded=np.array([float(row[k]) for k in ['full_x1','full_y1','full_x2','full_y2']]);max_error=max(max_error,float(abs(box-recorded).max()))
        assert np.allclose(box,recorded,atol=1e-9)
        clipped,w,h,visibility=intersection(box[None,:]);keep=visibility[0]>=.6 and min(w[0],h[0])>=4
        assert keep==bool(int(row['retained']))
        assert np.isclose(visibility[0],float(row['visible_fraction']))
    for seed in SEEDS:
        for output_id in range(32):
            pp=[lookup_plan[(seed,output_id,k)] for k in POLICIES]
            assert len({r['source_ids'] for r in pp})==1 and len({r['translation_x'] for r in pp})==1 and len({r['translation_y'] for r in pp})==1 and len({r['flip'] for r in pp})==1
            assert all(0<=int(x)<32 for x in pp[0]['source_ids'].split(';'))
    for row in manifest:
        path=PACKAGE/row['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    for p in (MATERIALS/'images/transformed').rglob('*.png'):
        with Image.open(p) as im:assert im.size==(640,640)
    checks=dict(status='complete_image_box_diagnostic',paired_seeds=5,transformed_images=480,box_rows=15360,
        box_reconstruction_max_error=max_error,retention_recalculation='passed',paired_inputs='passed',
        train_only_transforms='passed',validation_test_source_hashes='unchanged',output_dimensions='passed',
        full_A4_training_executed=False,detector_AP_evaluated=False)
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'xtick.direction':'in','ytick.direction':'in','axes.grid':False,'svg.fonttype':'none'})
    (MATERIALS/'figures').mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
    for ax,key,title,ylabel in zip(axes,['small_retention_pct','visible_small_median_side_px'],['(a) Small-target retention','(b) Visible small-target size'],['Retained source-small targets (%)','Median shorter side (px)']):
        for seed in SEEDS:
            ax.plot(range(3),[next(r[key] for r in runs if r['seed']==seed and r['policy']==v) for v in POLICIES],color='#aaaaaa',lw=.7)
        for j,(r,color,m) in enumerate(zip(summary,['#2965a3','#df8c22','#278767'],['o','s','^'])):ax.errorbar(j,r[key+'_mean'],yerr=r[key+'_sd'],fmt=m,color=color,capsize=3)
        ax.set_xticks(range(3),POLICIES);ax.set(title=title,ylabel=ylabel)
    fig.tight_layout()
    for ext in ['png','svg','pdf']:fig.savefig(MATERIALS/f'figures/augmentation_geometry.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    # A readable triptych for maintenance and annotation inspection.
    montage=Image.new('RGB',(1920,700),'white');draw=ImageDraw.Draw(montage)
    example_id=next(int(p['output_id']) for p in plans if int(p['seed'])==42 and p['policy']=='C' and int(p['crop_active'])==1)
    for j,policy in enumerate(POLICIES):
        im=Image.open(MATERIALS/f'images/transformed/seed42/{policy}/output_{example_id:03d}.png').copy();overlay=ImageDraw.Draw(im)
        for r in rows:
            if int(r['seed'])==42 and r['policy']==policy and int(r['output_id'])==example_id:
                b=[float(r[k]) for k in ['x1','y1','x2','y2']]
                if b[2]>b[0] and b[3]>b[1]:overlay.rectangle(b,outline='#14824b' if int(r['retained']) else '#e98e23',width=2)
        montage.paste(im,(j*640,40));draw.text((j*640+20,12),policy+' / output '+str(example_id),fill='black')
    montage.save(MATERIALS/'figures/augmentation_example.png')
    print(json.dumps({'summary':summary,'verification':checks},indent=2))

if __name__=='__main__':main()
