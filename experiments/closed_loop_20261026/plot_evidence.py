from common_local import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})
BLUE='#23658e';ORANGE='#c76c37';GREEN='#32846a'


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=600,bbox_inches='tight')
    plt.close(fig)


def main():
    a=rows(ROOT/'controlled_tracking_oracle_results.csv')
    b=rows(ROOT/'controlled_tracking_e2e_results.csv')
    fig,axs=plt.subplots(2,2,figsize=(9.8,6.3),constrained_layout=True)
    conditions=['translation','scale_variation','partial_occlusion','short_disappearance','re_entry','same_class_crossing']
    labels=['Translation','Scale','Partial\nocclusion','Short\ngap','Re-entry','Same-class\ncrossing']
    for ax,data,metric,title in [(axs[0,0],a,'IDF1','(a) Oracle identity F1'),(axs[0,1],b,'IDF1','(b) End-to-end identity F1'),
                                  (axs[1,0],b,'Region_Switch_Accuracy','(c) End-to-end region-switch accuracy'),
                                  (axs[1,1],b,'Dwell_time_MAE_seconds','(d) End-to-end dwell-time error')]:
        for offset,alg,color in [(-.18,'FrameIoU',ORANGE),(.18,'ByteTrack',BLUE)]:
            values=[float(next(r[metric] for r in data if r['condition']==c and r['association']==alg) or 'nan') for c in conditions]
            if metric=='Region_Switch_Accuracy':
                values=[100*v for v in values]
            ax.bar(np.arange(6)+offset,values,.34,label=alg,color=color)
        ax.set_xticks(range(6),labels,fontsize=8);ax.set_title(title,loc='left',fontsize=10)
        ax.set_ylabel('Seconds' if metric=='Dwell_time_MAE_seconds' else 'Percent')
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        if metric!='Dwell_time_MAE_seconds':
            ax.set_ylim(0,105)
    axs[0,1].legend(frameon=False,ncol=2,loc='upper right')
    fig.suptitle('Controlled controlled benchmark: fixed six-condition comparison',fontsize=12)
    save(fig,'controlled_tracking_six_conditions')
    deployment=rows(ROOT/'deployment_speed_accuracy_tradeoff.csv')
    fig,axs=plt.subplots(1,2,figsize=(8.6,3.7),constrained_layout=True)
    for r in deployment:
        if r['configuration'].startswith('CPU') or r['status'] not in ('completed','archived_completed'):
            continue
        x=float(r['end_to_end_fps']);y=float(r['mAP50_95'])*100
        color=ORANGE if r['precision']=='FP32' else BLUE
        axs[0].scatter(x,y,s=60,c=color,zorder=3)
        label=r['configuration'].replace('GPU_','').replace('_',' ')
        axs[0].annotate(label,(x,y),xytext=(4,7 if int(r['imgsz'])!=512 else -14),textcoords='offset points',fontsize=8)
    axs[0].axvline(15,color='#888888',ls='--',lw=1)
    axs[0].set_xlabel('End-to-end throughput (FPS)');axs[0].set_ylabel('Validation mAP50-95 (%)')
    axs[0].set_title('(a) Accuracy and throughput',loc='left')
    current=[r for r in deployment if r['configuration'].startswith('GPU')]
    x=np.arange(len(current));means=[float(r['mean_latency_ms']) for r in current];p95=[float(r['p95_latency_ms']) for r in current]
    axs[1].bar(x,means,.6,color=BLUE,label='Mean')
    axs[1].scatter(x,p95,color=ORANGE,marker='D',label='P95',zorder=3)
    axs[1].axhline(1000/15,color='#888888',ls='--',lw=1,label='15 FPS budget')
    axs[1].set_xticks(x,[r['configuration'].replace('GPU_','').replace('_','\n') for r in current])
    axs[1].set_ylabel('End-to-end latency (ms)');axs[1].set_title('(b) Latency distribution summary',loc='left')
    axs[1].legend(frameon=False,fontsize=7)
    for ax in axs:
        ax.grid(alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('Fixed Camera2 200 frames; FP32 archived, FP16 measured in this run',fontsize=10)
    save(fig,'deployment_accuracy_speed')
    print('Two evidence figures exported at 600 dpi with PDF companions',flush=True)


if __name__=='__main__':
    main()
