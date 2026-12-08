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
mpl.rcParams.update({'font.family':'Arial','mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.unicode_minus':False,'hatch.linewidth':.45})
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
# Fig3: signed changes and true paired absolute outcomes (not generated design-preview data).
f,axs=plt.subplots(2,3,figsize=(7.48,5.0));f.subplots_adjust(left=.09,right=.985,top=.93,bottom=.165,wspace=.40,hspace=.54)
for j,(key,absolute,yl,t,pos,div) in enumerate(zip(['correct_acceptance_difference_pp','selective_risk_difference_pp','estimated_mean_cycles_relative_change_pct'],['correct_acceptance_pct','selective_risk_pct','estimated_mean_cycles'],['Difference (pp)','Difference (pp)','Relative change (%)'],['Correct acceptance','Selective risk','Estimated cycles'],[True,False,False],[1,1,1e6])):
 ax=axs[0,j];v=p[key].to_numpy();xx=np.arange(5);co=[TEAL if (z>0)==pos else ORANGE for z in v];span=max(v.max(),0)-min(v.min(),0);pad=.22*span;ax.bar(xx,v,width=.63,color=co,edgecolor='#58636A',lw=.45);ax.axhline(0,color='#646C70',lw=.8);ax.axhline(v.mean(),color='#536E8C',lw=.9,ls='--');ax.set_ylim(min(v.min(),0)-pad,max(v.max(),0)+pad)
 for x,z in zip(xx,v):ax.annotate(f'{z:+.3f}' if 0<abs(z)<.005 else f'{z:+.2f}',(x,z),xytext=(0,3 if z>=0 else -3),textcoords='offset points',ha='center',va='bottom' if z>=0 else 'top',fontsize=7)
 ax.set_xticks(xx,p.seed.astype(str));ax.set_ylabel(yl);tag(ax,f'({chr(97+j)}) {t}');border(ax);ax.yaxis.set_major_locator(MaxNLocator(5))
 ax=axs[1,j]; piv=sw.pivot(index='method',columns='seed',values=absolute).apply(pd.to_numeric,errors='coerce'); b=piv.loc['B2',p.seed].to_numpy()/div; v=piv.loc['P15-Final',p.seed].to_numpy()/div
 for i,(bb,vv) in enumerate(zip(b,v)):
  if i%2==1:ax.axvspan(i-.48,i+.48,color='#F2F5F6',zorder=0)
  ax.plot([i-.15,i+.15],[bb,vv],color='#66727A',lw=.9,zorder=2)
 ax.scatter(xx-.15,b,s=12,fc=PURP,ec=INK,lw=.55,zorder=3);ax.scatter(xx+.15,v,s=13,fc='#A3CFA0',ec=DEEP,lw=.55,zorder=3);ax.set_xticks(xx,p.seed.astype(str));ax.set_xlabel('Seed');ax.set_ylabel(['Correct acceptance (%)','Selective risk (%)','Estimated cycles ($10^6$)'][j]);ax.set_xlim(-.45,4.45);ax.margins(y=.17);grid(ax);border(ax);ax.yaxis.set_major_locator(MaxNLocator(5))
f.legend(handles=[Rectangle((0,0),1,1,fc=TEAL,ec='#58636A',lw=.4,label='Favorable'),Rectangle((0,0),1,1,fc=ORANGE,ec='#58636A',lw=.4,label='Unfavorable'),Line2D([0],[0],color='#536E8C',ls='--',lw=.9,label='Mean change'),Line2D([0],[0],ls='',marker='o',mfc=PURP,mec=INK,ms=3.4,label=display['B2']),Line2D([0],[0],ls='',marker='o',mfc='#A3CFA0',mec=DEEP,ms=3.4,label=display['P15-Final'])],loc='lower center',bbox_to_anchor=(.53,.015),ncol=5,frameon=False,columnspacing=1.1)
save(f,'Fig03')
# Fig4: measured coordinates with direct labels and uniform small dot glyphs.
f, axs = plt.subplots(1, 2, figsize=(7.48, 3.65))
f.subplots_adjust(left=.092, right=.987, bottom=.16, top=.88, wspace=.30)
positions = [
    {"Full": (98.9,15.45), "B0": (96.2,14.15), "B1": (96.2,12.95),
     "B2": (80.1,8.0), "P-old": (89.0,8.52), "P15-Control": (90.0,6.60),
     "P15-A": (90.3,7.36), "P15-B": (79.7,5.40), "P15-Final": (85.6,5.98)},
    {"Full": (2.98,15.45), "B0": (1.42,14.35), "B1": (1.65,13.1),
     "B2": (1.11,7.6), "P-old": (1.50,8.45), "P15-Control": (2.1,6.36),
     "P15-A": (1.83,7.35), "P15-B": (2.62,5.40), "P15-Final": (1.16,5.50)},
]
for j, ax in enumerate(axs):
    ax.set(xlabel=["Acceptance rate (%)", "Mean DWT cycles ($10^6$)"][j],
           ylabel="Selective risk (%)", ylim=(4.75,16.3),
           xlim=(78.8,102) if j==0 else (1.06,3.08))
    ax.axhline(10, linestyle="--", color="#AE8865", linewidth=.75)
    ax.text(.04,.521,"10% target", transform=ax.transAxes, fontsize=7.2, color="#84674F")
    border(ax)
    tag(ax,["(a) Risk–coverage", "(b) Risk–efficiency"][j])
    for method in methods:
        if method == "P15-C":
            continue
        x = r.loc[method,"coverage_pct"] if j==0 else s.loc[method,"mean_cycles"]/1e6
        y = r.loc[method,"selective_risk_pct"]
        is_final = method == "P15-Final"
        color = DEEP if is_final else "#4D5962"
        ax.scatter(x,y,s=16 if is_final else 10,color=color,linewidths=0,zorder=4)
        label_text = "Util-MAC / Util-MCU" if method=="P15-B" else display[method]
        ha = "right" if method in ("Full","B0","B1") and j==0 or method=="Full" else "left"
        if j==1 and method=="P15-B":
            ha="center"
        ax.annotate(label_text,(x,y),xytext=positions[j][method],textcoords="data",
                    ha=ha,va="center",fontsize=7.0,color=color,
                    fontweight="bold" if is_final else "normal",linespacing=.98,
                    arrowprops={"arrowstyle":"-","color":"#96A0A7","lw":.46,
                                "shrinkA":1.8,"shrinkB":2},zorder=5)
save(f,"Fig04")
# Fig5 decision composition (horizontal exact count bars) and log-shaded matrix
A=raw[raw.method=='B2'].sort_values('global_input_index');B=raw[raw.method=='P15-Final'].sort_values('global_input_index');assert A.window_id.tolist()==B.window_id.tolist()
def state(t):return np.where(t.accepted==0,2,np.where(t.prediction==t.label,0,1))
mat=np.zeros((3,3),int);np.add.at(mat,(state(A),state(B)),1);assert mat.tolist()==[[3665,0,5],[0,256,19],[5,0,748]]
f,axs=plt.subplots(1,2,figsize=(7.48,3.2),gridspec_kw={'width_ratios':[1.34,1]});f.subplots_adjust(left=.17,right=.98,bottom=.19,top=.79,wspace=.38)
ax=axs[0];sel=['Full','B0','B2','P-old','P15-Final'];yy=np.arange(len(sel));bot=np.zeros(len(sel));
for k,co,lab in [('correct_accepted','#8EC6B5','Correct accept'),('wrong_accepted','#E4A19B','Wrong accept'),('rejected','#D6DDE4','Reject')]:
 v=r.loc[sel,k].to_numpy();ax.barh(yy,v,left=bot,color=co,height=.58,edgecolor='white',lw=.7,label=lab)
 for i,n in enumerate(v):
  if n:ax.text(bot[i]+n/2,i,f'{n:,}',va='center',ha='center',fontsize=5.7 if n<350 else 7.6,color=INK)
 bot+=v
ax.set_yticks(yy,[display[m] for m in sel]);ax.invert_yaxis();ax.set_xlim(0,4800);ax.set_xlabel('Number of windows');border(ax);tag(ax,'(a) Decision composition');ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.14,1.14),columnspacing=.8,handlelength=1.0)
ax=axs[1];cmap=LinearSegmentedColormap.from_list('trans',['#FFFFFF','#E3EAF1','#A3C6D4','#457B91']);ax.imshow(np.log1p(mat),cmap=cmap,vmin=0,vmax=np.log1p(mat.max()))
for i in range(3):
 for j in range(3):
  ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='white',lw=1.1));ax.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',fontsize=11,color='white' if mat[i,j]>=748 else INK,fontweight='bold' if (i,j)==(1,2) else 'normal')
ax.add_patch(Rectangle((1.5,.5),1,1,fill=False,edgecolor='#B87559',lw=1.4));ax.set_xticks(range(3),['Correct','Wrong','Reject']);ax.set_yticks(range(3),['Correct','Wrong','Reject']);ax.set_xlabel('FERC-TinyML');ax.set_ylabel(display['B2']);tag(ax,'(b) Paired transitions');ax.tick_params(length=0);border(ax)
save(f,'Fig05')
# Fig6: small means, short p95 ticks and exact cycle distributions.
f, axs = plt.subplots(1, 2, figsize=(7.48,3.65))
f.subplots_adjust(left=.168,right=.99,bottom=.22,top=.86,wspace=.35)
ax = axs[0]
yy = np.arange(len(methods))
me = s.mean_cycles.to_numpy()/1e6
p95 = s.p95_cycles.to_numpy()/1e6
for i, method in enumerate(methods):
    final = method == "P15-Final"
    color = cols[method]
    if final:
        ax.axhspan(i-.45,i+.45,color="#EAF3EF",zorder=0)
    ax.plot([me[i],p95[i]],[i,i],color=color,lw=.86,zorder=2)
    ax.plot(me[i],i,marker="o",ms=2.8,color=color,ls="",zorder=3)
    ax.plot(p95[i],i,marker="|",ms=6.0,mew=1.05,color=color,ls="",zorder=3)
ax.set_yticks(yy,names)
ax.invert_yaxis()
ax.set_xlim(1.05,3.3)
ax.set_xlabel(r"DWT cycles ($10^6$)")
grid(ax,"x")
border(ax)
tag(ax,"(a) Mean and p95")
ax.legend(handles=[Line2D([0],[0],marker="o",ls="",color=INK,ms=2.8,label="Mean"),
                   Line2D([0],[0],marker="|",ls="",color=INK,ms=6,mew=1.05,label="p95")],
          ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.68,1.01),
          handletextpad=.15,columnspacing=.7)
ax = axs[1]
for method, linestyle in [("B0","--"),("B2","-."),("P-old",":"),("Full","--"),("P15-Final","-")]:
    v = np.sort(raw.loc[raw.method==method,"cycles"].to_numpy())/1e6
    ax.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=display[method],
            color=DEEP if method=="P15-Final" else cols[method],
            lw=1.4 if method=="P15-Final" else 1.1,ls=linestyle)
ax.set(xlabel=r"DWT cycles ($10^6$)",ylabel="Empirical cumulative fraction",
       ylim=(0,1.02),xlim=(.8,3.35))
handles, curve_names = ax.get_legend_handles_labels()
f.legend(handles,curve_names,frameon=False,loc="lower center",bbox_to_anchor=(.57,.015),
         ncol=5,fontsize=7.3,columnspacing=1.1,handletextpad=.5)
tag(ax,"(b) Cycle distributions")
grid(ax,"both")
border(ax)
save(f,"Fig06")
