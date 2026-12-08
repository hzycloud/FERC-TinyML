"""Redraw manuscript Figures 3–7 from frozen, precomputed data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--alignment", action="store_true")
args = parser.parse_args()
D, O = args.data, args.out
O.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.unicode_minus':False,'hatch.linewidth':.45})
INK='#333b42'; BLUE='#88AFCF'; TEAL='#6DAE9F'; RED='#D88F8B'; PURP='#B3A2CB'; ORANGE='#E1B47E'; GRAY='#B8C0C8'; LIGHT='#F5F7F8'; DEEP='#386D64'; PALE=['#D7E9F3','#E0EFD6','#F3CFCA','#E3DBED','#F7E4C9']
methods=['B0','B1','B2','P-old','Full','P15-Control','P15-A','P15-B','P15-C','P15-Final']; names=['EE','FA-EE','EE+CIC','FA-EE+CIC','Full','Acc-MAC','Acc-MCU','Util-MAC','Util-MCU','FERC-TinyML']; cols=dict(zip(methods,[GRAY,'#C4B3D6',BLUE,PURP,'#8C969E','#A8C5DF',ORANGE,'#C9B6DA','#C9B6DA',TEAL])); marks=dict(zip(methods,['s','^','o','P','X','v','^','s','s','D']))
display = dict(zip(methods, names))
def read(s):
 path = D/s
 return pd.read_csv(path if path.exists() else D/Path(s).name)
def save(f,n):
 if args.alignment:
  from audit_panel_alignment import require_matplotlib_panel_alignment
  exemptions = ([{"panels":["a","b"],"checks":["panel-width"],
                  "reason":"Decision counts and the square paired matrix use distinct geometries."}]
                if n == "Fig05" else [])
  require_matplotlib_panel_alignment(f, panel_ids=[chr(97+i) for i in range(len(f.axes))],
    exemptions=exemptions, json_out=O/f"{n}.alignment.json", strict=True)
 f.savefig(O/f'{n}.pdf',facecolor='white'); f.savefig(O/f'{n}.svg',facecolor='white'); f.savefig(O/f'{n}.png',dpi=1000 if n in ('Fig02','FigA1') else 600,facecolor='white'); plt.close(f)
def tag(ax,t):ax.set_title(t,loc='left',pad=8,fontweight='normal')
def grid(ax,axis='y'):ax.grid(axis=axis,color='#DDE2E6',lw=.55,ls='--');ax.set_axisbelow(True)
def border(ax):
 for sp in ax.spines.values():sp.set_color('#7F878D')
def label(ax,x,y,t,**kw):ax.text(x,y,t,ha='center',va='center',color=INK,**kw)
p = read("software_results/fig04_paired_differences.csv").sort_values("seed")
sw = read("software_results/fig04_five_seed_metrics.csv")
r = read("mcu_results/fig05_risk_coverage_points.csv").set_index("method").loc[methods]
raw = read("mcu_results/fig07_mcu_cycles_raw.csv")
s = read("mcu_results/fig07_mcu_cycles_summary.csv").set_index("method").loc[methods]
assert len(raw) == 46980 and set(raw.groupby("method").size()) == {4698}
assert (r.correct_accepted+r.wrong_accepted+r.rejected == 4698).all()
assert np.allclose(raw.groupby("method").cycles.mean().reindex(methods),s.mean_cycles)
assert np.allclose(raw.groupby("method").cycles.quantile(.95).reindex(methods),s.p95_cycles)
assert r.loc["P15-B", ["coverage_pct", "selective_risk_pct"]].equals(r.loc["P15-C", ["coverage_pct", "selective_risk_pct"]])
assert s.loc["P15-B", ["mean_cycles", "p95_cycles"]].equals(s.loc["P15-C", ["mean_cycles", "p95_cycles"]])
# Fig7: three discrete-seed 3D views with exact numeric heatmaps underneath.
sel=['P15-Control','P15-A','P15-B','P15-C','P15-Final'];labs=['Control','A','B','C','Final'];seeds=[42,43,44,45,46]
f=plt.figure(figsize=(7.48,5.45));gs=f.add_gridspec(2,3,left=.09,right=.98,top=.94,bottom=.15,wspace=.29,hspace=.38,height_ratios=[1.3,1]);cc=['#8E9B65','#B08AC5','#72A2CB','#DDA568','#448F79'];titles=['Correct acceptance (pp)','Selective risk (pp)','Estimated cycles (%)']
for k,(key,sign,scale) in enumerate(zip(['correct_acceptance_pct','selective_risk_pct','estimated_mean_cycles'],[1,-1,-1],[1,1,100])):
 piv=sw.pivot(index='method',columns='seed',values=key).apply(pd.to_numeric,errors='coerce');base=piv.loc['B2',seeds].to_numpy();vv=piv.loc[sel,seeds].to_numpy();delta=(vv-base) if scale==1 else 100*(vv/base-1);a=np.column_stack([delta,delta.mean(axis=1)]);bound=max(abs(a).max(),.001)
 ax=f.add_subplot(gs[0,k],projection='3d');ax.set_title(f'({chr(97+k)}) {titles[k]}',fontsize=9,pad=5)
 for i in range(5):
  ax.plot(np.arange(5),np.full(5,i),delta[i],marker='o',ms=3.1,mfc='white',mec=cc[i],mew=.8,color=cc[i],lw=1.5 if i==4 else 1.0)
 ax.set_xticks(range(5),[str(s) for s in seeds]);ax.set_yticks(range(5),labs);ax.set_xlabel('Seed',labelpad=-2,fontsize=8);ax.set_zlabel('');ax.tick_params(axis='both',labelsize=7,pad=-1);ax.zaxis.set_major_locator(MaxNLocator(4));ax.view_init(elev=26,azim=-57);ax.set_box_aspect((1.12,1.12,.9));ax.set_xlim(-.2,4.2);ax.set_ylim(-.2,4.2);ax.set_proj_type('ortho')
 for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.pane.set_facecolor('#F4F5F6');axis.pane.set_edgecolor('#CED2D5');axis._axinfo['grid']['color']='#CDD2D6';axis._axinfo['grid']['linewidth']=.5
 ax=f.add_subplot(gs[1,k]);cm=LinearSegmentedColormap.from_list('div',['#E9A7A0','#FFFFFF','#8EC7B4']);ax.imshow(a*sign,cmap=cm,vmin=-bound,vmax=bound,aspect='auto')
 for i in range(5):
  for j in range(6):
   ax.text(j,i,f'{a[i,j]:+.1f}' if scale==100 else f'{a[i,j]:+.2f}',ha='center',va='center',fontsize=6.6,color=INK,fontweight='bold' if j==5 or i==4 else 'normal');ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='white',lw=.8))
 ax.axvline(4.5,color='#67747B',lw=.85);ax.add_patch(Rectangle((-.5,3.5),6,1,fill=False,edgecolor=DEEP,lw=1.1));ax.set_xticks(range(6),['42','43','44','45','46','Mean'],rotation=38);ax.set_yticks(range(5),labs if k==0 else ['']*5);ax.tick_params(length=0);tag(ax,f'({chr(100+k)}) Numerical differences');border(ax)
f.legend(handles=[Line2D([0],[0],color=co,marker='o',mfc='white',ms=3.5,label=l) for co,l in zip(cc,labs)],loc='upper center',bbox_to_anchor=(.53,.555),ncol=5,frameon=False,fontsize=7.5,columnspacing=1.5)
f.legend(handles=[Rectangle((0,0),1,1,fc='#8EC7B4',label='Favorable'),Rectangle((0,0),1,1,fc='#FFFFFF',ec='#A6A6A6',label='Zero / near zero'),Rectangle((0,0),1,1,fc='#E9A7A0',label='Unfavorable')],loc='lower center',bbox_to_anchor=(.53,.055),ncol=3,frameon=False,fontsize=7.5)
f.text(.53,.027,'Paired against the corresponding B2 seed; B and C coincide numerically.',ha='center',fontsize=7.5,color=INK)
save(f,'Fig07')
