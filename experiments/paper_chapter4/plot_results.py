"""Reproduce five paper figures from archived results only. No model imports/inference."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,os,tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='hospital_ch4_plot_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPORT=ROOT/'reports/matched_detection/20261020_115646'
EVAL=ROOT/'runs/matched_detection/20261020_115646/evaluation'
TRACK=ROOT/'openrobocare_tracking'
GO=TRACK/'functional_tracking_20261020'
CAM=TRACK/'camera2_supplement_20261020'
CLASSES=[21,2,24,52,55]
NAMES=['Hospital bed','Bedside monitor','Infusion pump','Ventilator','Wheelchair']
LABELS=['Hospital\nbed','Bedside\nmonitor','Infusion\npump','Ventilator','Wheelchair']
MODELS=['B0_half','A2','A4'];DISPLAY={'B0_half':'B0-full','A2':'A2','A4':'A4'}
COLORS={'B0_half':'#375a7f','A2':'#c58a35','A4':'#267f78'}
FIG=HERE/'figures';DATA=HERE/'data'
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.titlesize':12,'axes.labelsize':11,'legend.fontsize':10,
 'savefig.dpi':600,'figure.facecolor':'white','axes.facecolor':'white'})
INPUTS=set()


def read(path):
    path=Path(path);INPUTS.add(path)
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def load(path):
    path=Path(path);INPUTS.add(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(name,rows,fields=None):
    with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def save(fig,number):
    fig.savefig(FIG/f'fig{number}.png',dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    image=Image.open(FIG/f'fig{number}.png');assert abs(image.info['dpi'][0]-600)<1


def figure3():
    rows=read(REPORT/'comparison_five_devices.csv');write('fig3_class_split_data.csv',rows)
    write('overall_detection_data.csv',read(REPORT/'comparison_overall.csv'))
    fig,axs=plt.subplots(2,1,figsize=(7.6,5.8),sharex=True)
    for ax,split,letter in zip(axs,['val','test'],['a','b']):
        for j,m in enumerate(MODELS):
            vals=[100*float(next(r['AP50'] for r in rows if r['model']==m and r['split']==split and int(r['class_id'])==c)) for c in CLASSES]
            bars=ax.bar(np.arange(5)+(j-1)*.24,vals,.23,color=COLORS[m],label=DISPLAY[m])
            ax.bar_label(bars,labels=[f'{v:.1f}' for v in vals],fontsize=9,padding=2)
        ax.set_ylim(0,88);ax.set_ylabel('AP@0.5 (%)');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        ax.set_title(f'({letter}) '+('Validation: 882 images' if split=='val' else 'Test: 442 images'),loc='left')
    axs[0].legend(ncol=3,loc='upper right',frameon=False)
    axs[1].set_xticks(range(5),LABELS)
    fig.tight_layout(h_pad=1.2);save(fig,3)


def figure4():
    rows=[r for r in read(REPORT/'comparison_size_recall.csv') if r['class_id']!='pooled']
    write('fig4_scale_split_data.csv',rows)
    fig,axs=plt.subplots(3,2,figsize=(8.6,7.4),sharex=True)
    for i,(group,label) in enumerate([('<=1%','Small: area <=1%'),('(1%,5%]','Medium: 1% < area <=5%'),('>5%','Large: area >5%')]):
        for j,split in enumerate(['val','test']):
            ax=axs[i,j];matrix=np.full((3,5),np.nan);records={}
            for mi,m in enumerate(MODELS):
                for ci,c in enumerate(CLASSES):
                    row=next(r for r in rows if r['model']==m and r['class_id']==str(c) and r['split']==split and r['size_group']==group)
                    records[mi,ci]=row
                    if row['recall_conf025_iou050']!='':matrix[mi,ci]=float(row['recall_conf025_iou050'])*100
            cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#ededed')
            im=ax.imshow(matrix,cmap=cmap,vmin=0,vmax=100,aspect='auto')
            for (mi,ci),r in records.items():
                v=matrix[mi,ci];text=f'{v:.1f}\n{r["TP"]}/{r["GT"]}' if np.isfinite(v) else 'N/A\n0 GT'
                ax.text(ci,mi,text,ha='center',va='center',fontsize=9.4,color='white' if v>65 else '#161616')
            ax.set_yticks(range(3),[DISPLAY[m] for m in MODELS]);ax.set_xticks(range(5),LABELS,fontsize=9)
            ax.tick_params(length=0);ax.set_title(f'({chr(97+i*2+j)}) {split.upper()} | {label}',loc='left',fontsize=10.4)
    fig.subplots_adjust(left=.09,right=.91,bottom=.10,top=.95,wspace=.30,hspace=.37)
    cax=fig.add_axes([.94,.22,.018,.58]);fig.colorbar(im,cax=cax,label='Recall (%) at conf=0.25, IoU=0.5')
    save(fig,4)


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0


def figure5():
    source=ROOT/'data/hospital58_clean/test';objects=defaultdict(list)
    for label in sorted((source/'labels').glob('*.txt')):
        INPUTS.add(label)
        image=next((source/'images').glob(label.stem+'.*'))
        with Image.open(image) as im:w,h=im.size
        for line_index,line in enumerate(label.read_text(encoding='utf-8').splitlines()):
            c,x,y,bw,bh=map(float,line.split());c=int(c)
            if c in CLASSES:
                objects[c].append(dict(image_name=image.name,image_path=str(image),label_path=str(label),label_line=line_index+1,
                    class_id=c,relative_area=bw*bh,gt_x1=(x-bw/2)*w,gt_y1=(y-bh/2)*h,gt_x2=(x+bw/2)*w,gt_y2=(y+bh/2)*h))
    chosen={c:sorted(objects[c],key=lambda r:(r['relative_area'],r['image_name'],r['label_line']))[len(objects[c])//2] for c in CLASSES}
    prediction={m:defaultdict(list) for m in MODELS}
    for m in MODELS:
        for row in load(EVAL/f'{m}_test/predictions.json'):
            if row['category_id'] in CLASSES and row['score']>=.25:prediction[m][row['image_name'],row['category_id']].append(row)
    rows=[];fig,axs=plt.subplots(3,5,figsize=(10.4,5.9))
    for col,c in enumerate(CLASSES):
        obj=chosen[c];INPUTS.add(Path(obj['image_path']))
        image=Image.open(obj['image_path']).convert('RGB');w,h=image.size
        gt=[obj[k] for k in ['gt_x1','gt_y1','gt_x2','gt_y2']]
        padx=max((gt[2]-gt[0])*.65,32);pady=max((gt[3]-gt[1])*.65,32)
        crop=[max(0,gt[0]-padx),max(0,gt[1]-pady),min(w,gt[2]+padx),min(h,gt[3]+pady)]
        for mi,m in enumerate(MODELS):
            ax=axs[mi,col];ax.imshow(image);ax.set_xlim(crop[0],crop[2]);ax.set_ylim(crop[3],crop[1])
            ax.add_patch(Rectangle((gt[0],gt[1]),gt[2]-gt[0],gt[3]-gt[1],fill=False,ec='#c12578',lw=1.9,ls='--'))
            candidates=prediction[m].get((obj['image_name'],c),[])
            def pb(p):
                x,y,bw,bh=p['bbox'];return [x,y,x+bw,y+bh]
            best=max(candidates,key=lambda r:iou(gt,pb(r))) if candidates else None
            overlap=iou(gt,pb(best)) if best else 0
            # Show all same-class boxes intersecting the fixed GT-derived crop, not just successful boxes.
            shown=0
            for p in candidates:
                b=pb(p)
                if b[2]>crop[0] and b[0]<crop[2] and b[3]>crop[1] and b[1]<crop[3]:
                    shown+=1;ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,ec=COLORS[m],lw=1.4))
            ax.text(.02,.02,f'IoU {overlap:.2f} | local boxes {shown}',transform=ax.transAxes,fontsize=9.2,color='white',
                    bbox=dict(facecolor='black',alpha=.7,pad=2,edgecolor='none'))
            ax.set_xticks([]);ax.set_yticks([])
            if mi==0:ax.set_title(f'({chr(97+col)}) Q{col+1:02d} | '+LABELS[col],fontsize=11)
            if col==0:ax.set_ylabel(DISPLAY[m],fontsize=13)
            rows.append(dict(case_id=f'Q{col+1:02d}',class_name=NAMES[col],model=m,**obj,max_same_class_iou=overlap,
                best_overlap_score=best['score'] if best else '',local_boxes=shown,confidence_threshold=.25,
                selection_rule='median GT relative area; ties filename then label line; independent of predictions'))
    fig.suptitle('Fixed Test examples | dashed magenta: original GT | solid: archived predictions',fontsize=12,y=.995)
    fig.tight_layout(rect=[0,0,1,.97],w_pad=.35,h_pad=.55);save(fig,5)
    write('fig5_fixed_image_cases.csv',rows)


def figure6():
    regions=read(GO/'openrobocare_region_tracks.csv');rows=[r for r in regions if r['clip_id']=='C02_OT11_Task15']
    wheel=[r for r in read(CAM/'smoke/11-1-9_2_rgb/detections.csv') if r['class_id']=='1']
    camera_clip=next(r for r in read(CAM/'selected_camera2_clips.csv') if r['clip_id']=='11-1-9_2_rgb')
    camera_fps=float(camera_clip['fps'])
    clips=read(TRACK/'review_20261020/selected_tracking_clips.csv');clip=next(r for r in clips if r['ClipID']=='C02_OT11_Task15')
    fig=plt.figure(figsize=(9.6,6.0));grid=fig.add_gridspec(2,3,height_ratios=[1,1.65],hspace=.35,wspace=.4)
    top=grid[0,:].subgridspec(1,5,wspace=.04)
    for i,fid in enumerate([17,200,400,700,899]):
        path=Path(clip['FramesAbsolutePath'])/f'{fid:06d}.jpg';INPUTS.add(path)
        image=Image.open(path);ax=fig.add_subplot(top[0,i]);ax.imshow(image)
        r=next(r for r in rows if int(r['frame_id'])==fid)
        x1,y1,x2,y2=[float(r[k]) for k in ['x1','y1','x2','y2']]
        ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec='#20bd69',lw=1.4))
        ax.set_title(f'Frame {fid}\nID {r["track_id"]}',fontsize=10);ax.axis('off')
    ax=fig.add_subplot(grid[1,0]);path=Path(clip['FramesAbsolutePath'])/'000100.jpg';INPUTS.add(path);ax.imshow(Image.open(path))
    polygons=load(GO/'region_polygons.json')['clips']['C02_OT11_Task15']
    for name,points in polygons.items():
        ax.add_patch(Polygon(points,fill=False,ec='#e2be40',lw=1.2));p=points[0]
        ax.text(p[0]+25,p[1]+65,name.replace(' ','\n'),va='top',fontsize=8,color='white',bbox=dict(facecolor='black',alpha=.5,pad=1,edgecolor='none'))
    ax.plot([min(1917,max(2,float(r['point_x']))) for r in rows],[min(1077,max(2,float(r['point_y']))) for r in rows],c='#16b66d',lw=2)
    ax.set_title('(b) Frozen image polygons\nBottom-center path at image border',fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    center=grid[1,1].subgridspec(2,1,height_ratios=[.3,1],hspace=.44)
    ax=fig.add_subplot(center[0,0]);states=np.zeros(899)
    for r in rows:states[int(r['frame_id'])-1]=1 if r['region']=='Bed Zone' else 2
    ax.imshow(states.reshape(1,-1),extent=[0,899/29.97,0,1],aspect='auto',cmap=ListedColormap(['#d9d9d9','#2c9a75','#be8b31']),vmin=0,vmax=2)
    ax.set_yticks([]);ax.set_xticks([]);ax.set_title('(c) Region state and point variation\nGray: no returned track; green: Bed Zone',fontsize=9.5)
    ax.set_ylim(-.15,1.15)
    ax=fig.add_subplot(center[1,0]);ax.plot([float(r['timestamp']) for r in rows],[float(r['point_x']) for r in rows],color='#267f78',lw=1)
    ax.set_xlim(0,899/29.97);ax.set_xlabel('Clip time (s)');ax.set_ylabel('Bottom-center x (px)',fontsize=9)
    ax.grid(alpha=.18)
    ax=fig.add_subplot(grid[1,2]);maxima={}
    for r in wheel:
        f=int(r['frame_id']);maxima[f]=max(maxima.get(f,0),float(r['confidence']))
    ax.scatter(list(maxima),list(maxima.values()),s=12,c='#bd6c35',label='Returned candidates')
    ax.axhline(.6,color='#b64a4a',ls='--',lw=1.2,label='New-track threshold 0.6')
    ax.set_xlim(1,200);ax.set_ylim(0,.7);ax.set_xlabel('Camera2 frame');ax.set_ylabel('Wheelchair score')
    ax.set_title('(d) Camera2 wheel-chair candidates\nOT11 Task9: no wheelchair track',fontsize=9.5)
    ax.legend(fontsize=7.5,loc='lower right',frameon=False)
    fig.suptitle('(a) GoPro C02: same predicted bed ID at five fixed frames',fontsize=13,y=.995)
    fig.subplots_adjust(top=.87,bottom=.09,left=.025,right=.99);save(fig,6)
    exported=[]
    for r in rows:exported.append(dict(record_type='gopro_returned_bed',clip_id=r['clip_id'],frame_id=r['frame_id'],
        timestamp=r['timestamp'],track_id=r['track_id'],point_x=r['point_x'],point_y=r['point_y'],region=r['region'],confidence=r['confidence']))
    for fid in range(1,201):exported.append(dict(record_type='camera2_max_wheelchair_score',clip_id='11-1-9_2_rgb',frame_id=fid,
        timestamp=(fid-1)/camera_fps,track_id='',point_x='',point_y='',region='',confidence=maxima.get(fid,'')))
    write('fig6_functional_evidence.csv',exported)
    go=read(GO/'openrobocare_functional_metrics.csv');cam=read(CAM/'camera2_smoke_metrics.csv');summary=[]
    for r in go:
        if r['clip_id']!='ALL' and r['class_id']=='0':summary.append(dict(view='GoPro',clip_id=r['clip_id'],bed_tracks=r['number_of_tracks'],
            bed_coverage=r['tracked_frame_coverage'],wheelchair_tracks=next(q['number_of_tracks'] for q in go if q['clip_id']==r['clip_id'] and q['class_id']=='1'),
            bed_longest_run=r['longest_track_length'],predicted_switches=0))
    for r in cam:
        if r['class_id']=='0':summary.append(dict(view='Camera2',clip_id=r['clip_id'],bed_tracks=r['number_of_tracks'],bed_coverage=r['track_coverage'],
            wheelchair_tracks=next(q['number_of_tracks'] for q in cam if q['clip_id']==r['clip_id'] and q['class_id']=='1'),
            bed_longest_run=r['longest_continuous_run'],predicted_switches=r['predicted_region_switches']))
    write('fig6_clip_summary.csv',summary)


def figure7():
    cpu=read(CAM/'benchmark_cpu/frame_timings.csv');gpu=read(CAM/'benchmark_gpu/frame_timings.csv')
    assert len(cpu)==len(gpu)==200 and [r['frame_id'] for r in cpu]==[r['frame_id'] for r in gpu]
    data=[]
    for device,rows in [('CPU',cpu),('GPU',gpu)]:
        for r in rows:data.append(dict(device=device,**{k:v for k,v in r.items() if k!='device'}))
    write('fig7_paired_frame_latencies.csv',data)
    summary=load(CAM/'paired_benchmark.json');write('fig7_runtime_summary.csv',[dict(r['runtime'],device=d) for d,r in summary['runs'].items()])
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.8))
    for rows,name,color in [(cpu,'CPU','#375a7f'),(gpu,'GPU MX330','#267f78')]:
        latency=np.array([float(r['end_to_end_seconds'])*1000 for r in rows]);ordered=np.sort(latency)
        axs[0].step(ordered,np.arange(1,201)/200,where='post',label=name,c=color,lw=1.8)
        p95=np.percentile(latency,95);axs[0].plot([p95],[.95],'o',c=color,ms=4)
    axs[0].set_xlabel('End-to-end latency (ms)');axs[0].set_ylabel('Empirical cumulative probability')
    axs[0].set_title('(a) Paired 200-frame latency distributions',loc='left',fontsize=11)
    axs[0].legend(frameon=False);axs[0].grid(alpha=.18)
    g=np.array([float(r['end_to_end_seconds'])*1000 for r in gpu])
    axs[1].plot(np.arange(1,201),g,c='#267f78',lw=1,label='GPU per-frame latency')
    axs[1].axhline(1000/15,ls='--',c='#bc4d44',label='15 FPS input budget')
    axs[1].set_xlabel('Paired input frame');axs[1].set_ylabel('End-to-end latency (ms)')
    axs[1].set_title('(b) GPU trace against source-frame budget',loc='left',fontsize=11)
    axs[1].legend(frameon=False,fontsize=8.5);axs[1].grid(alpha=.18)
    fig.tight_layout(w_pad=1.7);save(fig,7)


def main():
    FIG.mkdir(exist_ok=True,parents=True);DATA.mkdir(exist_ok=True,parents=True)
    for plot in [figure3,figure4,figure5,figure6,figure7]:plot();print(plot.__name__+' complete',flush=True)
    provenance=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(INPUTS)]
    write('source_provenance.csv',provenance)
    print('Five figures and traceable CSV tables completed; no inference/training/GT synthesis.',flush=True)


if __name__=='__main__':main()
