"""Compact version of P-series fixed-checkpoint diagnostics for the manuscript."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    root=Path(__file__).resolve().parents[1]
    with (root/'materials/complete_example/tables/P4_fixed_gradient_summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'xtick.direction':'in','ytick.direction':'in','axes.grid':False})
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
    for k,(v,color,marker) in enumerate(zip(['U','A','AD','AM'],['#2965a3','#df8c22','#278767','#8d5f9c'],['o','s','^','D'])):
        rr=[next(r for r in rows if r['variant']==v and r['group']==g) for g in ['small_easy','small_hard']]
        for ax,key,scale in zip(axes,['mean_weight','foreground_share'],[1,100]):
            ax.errorbar(np.arange(2)+(k-1.5)*.13,[float(r[key+'_mean'])*scale for r in rr],yerr=[float(r[key+'_sd'])*scale for r in rr],color=color,marker=marker,ls='none',capsize=3,label=v)
    for ax in axes:ax.set_xticks([0,1],['Easy small','Hard small']);ax.set_xlim(-.35,1.35)
    axes[0].set(title='(a) Target weight',ylabel='Weight (unitless)')
    axes[1].set(title='(b) Foreground contribution',ylabel='Sum of individual norms (%)',ylim=(0,65))
    axes[0].legend(frameon=False,ncol=2,fontsize=9,loc='center left')
    fig.tight_layout()
    fig.savefig(root/'materials/complete_example/figures/Word_S1_gradient_diagnostic.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
