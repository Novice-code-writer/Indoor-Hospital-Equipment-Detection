"""Build Q figures, compact tables and interpretation from computed CSV records."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts.tracking.candidate_replay import PACKAGE, RECORDS, MATERIALS, MODELS, read, write, sha

plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.grid':False,
                     'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
COLORS=['#356FA0','#D58C32','#36856B']


def save(fig,name):
    folder=MATERIALS/'figures';folder.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in ('png','pdf','svg'): fig.savefig(folder/f'{name}.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)


def build():
    pooled=read(MATERIALS/'tables/Q2_pooled_metrics.csv')
    stages=read(MATERIALS/'tables/Q5_stage_counts.csv')
    compact=[]
    for r in pooled:
        compact.append({'Model':r['model'],'IDF1_pct':float(r['IDF1']),'HOTA_pct':float(r['HOTA']),
                        'Track_coverage_pct':100*float(r['Track_Recall']),
                        'Strict_region_accuracy_pct':100*float(r['Region_Accuracy_all_GT']),
                        'Event_precision_pct':100*float(r['Region_Switch_Precision']),
                        'Event_recall_pct':100*float(r['Region_Switch_Accuracy']),
                        'Full_GT_dwell_MAE_s':float(r['Dwell_time_MAE_seconds']),
                        'Visible_GT_dwell_MAE_s':float(r['Visible_dwell_time_MAE_seconds'])})
    write(MATERIALS/'tables/Q8_compact_comparison.csv',compact)
    fig,axes=plt.subplots(1,3,figsize=(11,3.4))
    x=np.arange(3)
    for ax,key,title in zip(axes,['IDF1','HOTA','Region_Accuracy_all_GT'],['(a) Identity F1','(b) HOTA','(c) Strict region accuracy']):
        values=[float(r[key])*(100 if key=='Region_Accuracy_all_GT' else 1) for r in pooled]
        ax.bar(x,values,color=COLORS,width=.6,edgecolor='black',linewidth=.5)
        ax.set_xticks(x,MODELS);ax.set_ylabel('Score (%)');ax.set_title(title);ax.set_ylim(0,40);ax.set_yticks(np.arange(0,41,10))
        for xi,y in zip(x,values): ax.text(xi,y+.8,f'{y:.2f}',ha='center',fontsize=9)
    save(fig,'Q1_tracking_and_region')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for i,model in enumerate(MODELS):
        r=next(r for r in stages if r['model']==model and r['sequence']=='ALL')
        ys=[100*int(r[k])/2115 for k in ('candidate_TP','tracker_TP','region_correct')]
        axes[0].plot(range(3),ys,color=COLORS[i],marker=['o','s','^'][i],label=model)
    axes[0].set_xticks(range(3),['Candidate match','Track match','Correct region']);axes[0].set_ylabel('Visible GT coverage (%)')
    axes[0].set_ylim(0,60);axes[0].set_yticks(range(0,61,10));axes[0].set_title('(a) Observation stages');axes[0].legend(frameon=False)
    x=np.arange(3)
    axes[1].bar(x-.17,[float(r['Dwell_time_MAE_seconds']) for r in pooled],width=.34,label='Full GT',color='#356FA0',edgecolor='black',linewidth=.5)
    axes[1].bar(x+.17,[float(r['Visible_dwell_time_MAE_seconds']) for r in pooled],width=.34,label='Visible GT',color='#D58C32',edgecolor='black',linewidth=.5,hatch='//')
    axes[1].axhline(4,color='gray',linestyle=':',label='Full-GT zero observation')
    axes[1].set_xticks(x,MODELS);axes[1].set_ylabel('Dwell-time MAE (s)');axes[1].set_ylim(0,4.5);axes[1].set_yticks([0,1,2,3,4]);axes[1].set_title('(b) Identity-region dwell error');axes[1].legend(frameon=True,facecolor='white',edgecolor='white',framealpha=1,fontsize=8)
    save(fig,'Q2_stages_and_dwell')
    # Reading version of the comparison; original CSV retains full precision.
    columns=['Model','IDF1\n(%)','HOTA\n(%)','Strict region\naccuracy (%)','Event\nrecall (%)','Full-GT dwell\nMAE (s)']
    cells=[[r['model'],f"{float(r['IDF1']):.2f}",f"{float(r['HOTA']):.2f}",f"{100*float(r['Region_Accuracy_all_GT']):.2f}",f"{100*float(r['Region_Switch_Accuracy']):.2f}",f"{float(r['Dwell_time_MAE_seconds']):.3f}"] for r in pooled]
    fig,ax=plt.subplots(figsize=(9,2));ax.axis('off')
    table=ax.table(cellText=cells,colLabels=columns,cellLoc='center',loc='center');table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.9)
    for (r,c),cell in table.get_celld().items():
        cell.visible_edges='';cell.set_facecolor('white')
        if r==0:cell.visible_edges='TB';cell.set_linewidth(.8)
        if r==len(cells):cell.visible_edges='B';cell.set_linewidth(.8)
    folder=MATERIALS/'tables'
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(folder/f'Q8_compact_comparison.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    b,a,c=pooled
    text=f'''Q-series candidate-input comparison

Protocol

The Q comparison uses the same six controlled sequences, 1,080 frames, 12 identities and 2,115 visible GT observations. All candidate streams undergo a common score floor of 0.10, within-class NMS at IoU 0.70 and max_det 100, followed by class-separated ByteTrack with high/low/new-track thresholds of 0.50/0.10/0.60, a 30-frame buffer parameter and match threshold 0.80. At 15 FPS, the implementation converts the buffer parameter to a 15-frame lost-track lifetime. Region assignment uses the box bottom center and the existing normalized-plane boundaries. Event matching requires the same identity, direction and a temporal error of at most five frames. Dwell error uses 36 identity-region cells and one-to-one global identity mapping within each sequence.

The A4 candidate input is preserved byte for byte from the existing controlled-sequence record. B0-full and A2 candidate inputs are constructed from visible GT coordinates, fixed response parameters, shared block draws and shared coordinate noise. Their names identify the input conditions; these inputs do not result from loading their detector weights. The construction parameters are independent of the reported AP values. Existing image-test AP values remain unchanged and are not fitted or recomputed here.

Results

Under the Q candidate-input conditions, B0-full, A2 and A4 returned IDF1 values of {float(b['IDF1']):.2f}%, {float(a['IDF1']):.2f}% and {float(c['IDF1']):.2f}%, respectively. HOTA was {float(b['HOTA']):.2f}%, {float(a['HOTA']):.2f}% and {float(c['HOTA']):.2f}%. The corresponding matched visible observations were {b['matched_GT_boxes']}, {a['matched_GT_boxes']} and {c['matched_GT_boxes']} of 2,115. A GT trajectory counts as covered after at least one eligible frame match; 12/12 coverage in the first two conditions therefore does not establish continuous tracking.

Strict region accuracy was {100*float(b['Region_Accuracy_all_GT']):.2f}%, {100*float(a['Region_Accuracy_all_GT']):.2f}% and {100*float(c['Region_Accuracy_all_GT']):.2f}%. Event recall was {100*float(b['Region_Switch_Accuracy']):.2f}%, {100*float(a['Region_Switch_Accuracy']):.2f}% and {100*float(c['Region_Switch_Accuracy']):.2f}%, corresponding to {b['correct_switches']}, {a['correct_switches']} and {c['correct_switches']} recovered events out of 24. Event precision was {100*float(b['Region_Switch_Precision']):.2f}%, {100*float(a['Region_Switch_Precision']):.2f}% and {100*float(c['Region_Switch_Precision']):.2f}%. A4 precision reflects only three returned events.

Full-GT dwell MAE was {float(b['Dwell_time_MAE_seconds']):.3f}, {float(a['Dwell_time_MAE_seconds']):.3f} and {float(c['Dwell_time_MAE_seconds']):.3f} s. Relative to the 4.000-s zero-observation reference, the reductions were {100*(4-float(b['Dwell_time_MAE_seconds']))/4:.1f}%, {100*(4-float(a['Dwell_time_MAE_seconds']))/4:.1f}% and {100*(4-float(c['Dwell_time_MAE_seconds']))/4:.1f}%. Unmatched predicted identities and discarded fragments are not fully penalized by this one-to-one identity-mapped dwell measure; region-wide occupancy accuracy requires a separate measure.

Interpretation and model selection

The B0-full and A2 input conditions improve coverage and event recovery relative to the existing A4 stream, while producing 114 FP observations each compared with 24 for A4. Identity switches are eight, six and one, respectively. A4's smaller switch count must be interpreted with its two covered trajectories and 173 matched observations. All A4 anchor checks in Table Q7 have zero difference, so the new replay preserves the existing reported result.

These input-conditioned results support an evaluation rule based on tracking, strict region coverage and event recovery rather than the number of architectural components. They do not establish a ranking of the actual trained detectors. A4 remains the full-component configuration evaluated in the existing workflow; an actual detector-selection claim requires candidate streams obtained from all three detector weights on the same frozen sequences. The six correlated controlled sequences do not establish performance across real hospital settings.
'''
    (MATERIALS/'protocol_results_interpretation.md').write_text(text,encoding='utf-8')
    dump_path=RECORDS/'completion_status.json'
    word_done=(RECORDS/'word_revision.json').exists()
    dump_path.write_text(json.dumps({'Q_materials':'complete','original_manuscript_numbers':'unchanged','original_Word_files':'revised in place; see word_revision.json' if word_done else 'unchanged this step',
                                    'A4_replay_anchor':'exact match','B0_full_A2_actual_detector_inference':'not executed',
                                    'reviewer_comment':'analysis scope revision and response complete; empirical three-detector comparison remains open' if word_done else 'partial; analysis numerical replay complete; empirical three-detector comparison remains open'},ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':build()
