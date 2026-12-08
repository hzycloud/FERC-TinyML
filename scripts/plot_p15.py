"""P15 real-data figures. Fixed-subject seeds and one-board repeats are descriptive."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from p15_hardware import ROOT,OUT,sha,write

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':8,
    'legend.fontsize':6,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--qa-scripts',type=Path,required=True); args=parser.parse_args()
    sys.path.insert(0,str(args.qa_scripts)); from audit_panel_alignment import require_matplotlib_panel_alignment
    target=ROOT/'figures'; target.mkdir(exist_ok=True)
    def save(fig,name):
        require_matplotlib_panel_alignment(fig,json_out=str(ROOT/f'reports/p15/{name}.alignment.json'),strict=True)
        fig.savefig(target/f'{name}.svg')
        fig.savefig(target/f'{name}.pdf')
        fig.savefig(target/f'{name}.png',dpi=600)
        plt.close(fig)
    d=pd.read_csv(ROOT/'reports/p15/software_metrics.csv')
    names=['B0','B1','B2','P-old','Full','P15-Control','P15-A','P15-B','P15-C','P15-Final']
    colors=['#a5a5a5','#666666','#315578','#a77b4a','#c4c4c4','#9990b8','#7868a1','#5e8e9c','#346b7c','#247b67']
    markers=['o','s','D','^','v','P','X','<','>','*']
    fig,ax=plt.subplots(figsize=(7.1,4.0)); fig.subplots_adjust(left=.11,right=.98,bottom=.24,top=.94)
    for name,color,marker in zip(names,colors,markers):
        q=d[d.method==name]
        ax.scatter(q.acceptance*100,q.risk*100,s=15,c=color,marker=marker,alpha=.45,linewidths=.5)
        ax.scatter(q.acceptance.mean()*100,q.risk.mean()*100,s=55,c=color,marker=marker,label=name,edgecolors='black',linewidths=.35)
    ax.axhline(10,color='#888888',linestyle='--',linewidth=.6)
    ax.set(xlabel='Acceptance (%)',ylabel='Selective risk (%)',xlim=(61,103),ylim=(0,21))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=5,columnspacing=1.4)
    ax.set_title('P15 software: all five fixed-subject seeds and their means',fontsize=8)
    save(fig,'P15_Risk_Coverage')
    p=json.loads((OUT/'component_profile.json').read_text()); a=np.asarray(p['mean_by_exit'])
    labels=['Convolution','Pooling','Evidence head','Base decision','Feature construction','Old correction','New linear','Terminal score','Accept gate']
    fig,ax=plt.subplots(figsize=(7.1,4.1)); fig.subplots_adjust(left=.27,right=.97,bottom=.15,top=.90)
    for k,color,marker in zip(range(3),['#315578','#6f9aaa','#b09b82'],['o','s','^']):
        values=a[k]; positive=values>0
        ax.scatter(values[positive],np.flatnonzero(positive)+(k-1)*.18,s=25,marker=marker,color=color,label=f'Exit {k+1}')
    ax.set_yticks(range(9),labels); ax.invert_yaxis(); ax.set_xscale('log'); ax.set_xlim(15,3e6)
    ax.tick_params(axis='x',labelsize=8)
    ax.set_xlabel('Measured inclusive DWT cycles (log scale)')
    ax.set_title('P15 component means: 32 development inputs × 3 repetitions',fontsize=8)
    ax.legend(loc='upper left'); save(fig,'P15_Component_Cost')
    energy=json.loads((ROOT/'results/p14/full-study-20261118/analysis.json').read_text())
    values=np.asarray(energy['P_B2_percent_by_block'])
    fig,ax=plt.subplots(figsize=(7.1,3.0)); fig.subplots_adjust(left=.13,right=.96,bottom=.18,top=.87)
    ax.scatter(np.arange(1,6),values,s=40,color='#a77b4a',marker='o'); ax.axhline(0,color='#888888',linewidth=.6)
    ax.set(xticks=np.arange(1,6),xlabel='Temporal block (one board)',ylabel='P-old / B2 energy-proxy difference (%)',ylim=(-.4,7),xlim=(.5,5.5))
    ax.set_title('P14: five positive proxy differences; absolute energy not established',fontsize=8)
    save(fig,'P15_P14_Proxy_Evidence')
    write(ROOT/'reports/p15/figure_sources.json',dict(status='REAL_DATA_RENDERED',backend='Python matplotlib',sources={str(path.relative_to(ROOT)):sha(path) for path in [ROOT/'reports/p15/software_metrics.csv',OUT/'component_profile.json',ROOT/'results/p14/full-study-20261118/analysis.json']},
        figures=['P15_Risk_Coverage','P15_Component_Cost','P15_P14_Proxy_Evidence'],
        exclusions='Third-exit new-linear is zero because no head executes; zero omitted only on log-axis component plot, retained in source. No seed or temporal block omitted.',
        uncertainty='Every seed shown with larger arithmetic mean symbol; no IID intervals or significance. Component plot is descriptive repeated-input mean. Proxy plot shows all five temporal blocks.'))
    print('Rendered 3 figures from verified real sources')


if __name__=='__main__': main()
