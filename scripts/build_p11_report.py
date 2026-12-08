"""Real-data P11 factorial statistics, reports and editable scientific figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from run_p11 import ROOT, OUT, TABLES, FAMILIES, read_json, write_json, history_hashes
from build_p10_report import seed_summary, LABELS, fmt  # pure helpers; no P10 writes
from ferc_tinyml.data import sha256
from ferc_tinyml.study_metrics import risk_coverage_curve
from ferc_tinyml.p9_diagnosis import pareto_mask

GROUPS = list(LABELS)
COLORS = dict(F1='#777777', F2='#3c78a8', F3='#8064a2', F4='#b65d2d')
METRICS = ['accuracy','auroc','auprc','aurc','acceptance','risk','correct_acceptance','wrong_acceptance','mean_depth',
           'mean_accounted_macs','p95_accounted_macs','efficiency_million','brier','exit1','exit2','exit3']
CONTRASTS = {'F2-F1': ('F2','F1'), 'F4-F3': ('F4','F3'), 'F3-F1': ('F3','F1'),
             'F4-F2': ('F4','F2'), 'F4-F1': ('F4','F1'), 'E4-F3': ('E4','F3')}
FIGURES = ROOT / 'figures'


def statistics(values):
    values = np.asarray(values, float); valid = values[np.isfinite(values)]
    return dict(total_n=len(values), valid_n=len(valid),
                **(seed_summary(valid) if len(valid) else dict(mean=None,std=None,ci_low=None,ci_high=None)))


def paired(data, group, metric, contrast):
    frame = data[data.group == group].pivot(index='seed', columns='variant', values=metric)
    a, b = CONTRASTS[contrast]
    return (frame[a] - frame[b]).to_numpy()


def export_statistics(data, interactions):
    rows = []; effects = []; interaction_summary = []
    for (group, variant), frame in data.groupby(['group','variant'], sort=False):
        for metric in METRICS: rows.append(dict(group=group,variant=variant,metric=metric,**statistics(frame[metric])))
    for group in GROUPS:
        for metric in METRICS:
            for contrast in CONTRASTS: effects.append(dict(group=group,metric=metric,contrast=contrast,**statistics(paired(data,group,metric,contrast))))
    for (group, metric), frame in interactions.groupby(['group','metric'], sort=False):
        for contrast in ['score_old_route','route_old_score','score_new_route','route_new_score','interaction']:
            interaction_summary.append(dict(group=group,metric=metric,contrast=contrast,**statistics(frame[contrast])))
    pd.DataFrame(rows).to_csv(TABLES / 'seed_summary.csv',index=False)
    pd.DataFrame(effects).to_csv(TABLES / 'paired_effects.csv',index=False)
    pd.DataFrame(interaction_summary).to_csv(TABLES / 'interaction_summary.csv',index=False)
    return pd.DataFrame(effects), pd.DataFrame(interaction_summary)


def calibration_summary(calibration):
    rows = []; budgets = []
    for run in calibration['results']:
        for name, item in run['certificates'].items():
            c = item['certificate']; first = item['candidates'][0]
            reason = ('zero_accepts' if first['n']==0 else ('empirical_risk' if first['empirical_risk']>.1 else 'cp_bound')) if c['null'] else 'NON_NULL'
            suffix = [p for p in item['candidates'] if p['diagnostic_only']]
            rows.append(dict(group=run['group'],seed=run['seed'],variant=name,cic_null=c['null'],reason=reason,
                             first_n=first['n'],first_m=first['m'],first_upper_bound=first['upper_bound'],threshold=c['threshold'],
                             later_unvisited_passes=sum(p['individually_passes'] for p in suffix),
                             prefix_blocked_with_later_pass=bool(c['null'] and any(p['individually_passes'] for p in suffix))))
        for name, status in run['budget_matching'].items(): budgets.append(dict(group=run['group'],seed=run['seed'],variant=name,**status))
    frame = pd.DataFrame(rows); frame.to_csv(TABLES / 'cic_failure_summary.csv',index=False)
    pd.DataFrame(budgets).to_csv(TABLES / 'budget_feasibility.csv',index=False)
    return frame, pd.DataFrame(budgets)


def matching_development_summary(frame, criterion):
    """Summarise a frozen matching criterion without filling failed seeds."""
    if criterion != 'joint_risk_acceptance':
        return float(frame.development_acceptance.mean()), int(frame.matched.eq(True).sum())
    # A joint target is only achieved after its pre-frozen thinning draw.  An
    # infeasible seed contributes zero achieved acceptance; omitting it would
    # silently turn a partial match into a full-cohort result.
    achieved = (
        pd.to_numeric(frame.development_acceptance, errors='coerce').fillna(0)
        * pd.to_numeric(frame.thinning, errors='coerce').fillna(0)
    )
    return float(achieved.mean()), int(frame.feasible_joint.eq(True).sum())


def write(path, text):
    path.write_text(text.rstrip('\n')+'\n',encoding='utf-8',newline='\n')


def append_section(path, marker, text):
    prefix = path.read_text(encoding='utf-8').split(marker)[0]
    write(path,prefix+'\n'+marker+'\n\n'+text)


def reports(data, matching, effects, interactions, failure, budgets, evaluation, selection):
    stats_note = ('数值为五种子算术均值，SD和近似95% Student-t区间见seed_summary.csv；配对差与区间见paired_effects.csv。'
                  '区间只描述固定主体/冻结骨干上种子变化，n最多5，不是独立受试者总体区间。n<2的SD/区间记NULL；'
                  '风险只在实际有接受样本时定义，逐行列有效n。多组探索比较不作显著性/同时置信声明，不将窗口当IID重复。')
    text = '# P11-D：风险—接受率—计算成本匹配与完整结果\n\n'
    text += '11组×5种子=55次运行，12个保留策略（包含重复历史E组）共660条指标；旧真实INT8出口缓存经SHA核验后执行新路由/评分回放，非新硬件测量。全部历史E组220项路由/评分/CIC核对通过。\n\n'+stats_note+'\n\n'
    text += '|组|策略|准确率%|AUROC|AP|AURC|接受%|风险% (有效n)|正确接受%|错误接受%|mean/p95总MAC|深度|效率/百万MAC|NULL|\n|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|\n'
    for group in GROUPS:
        for name in ['E1','E2','E3','E4',*FAMILIES,*[n+'-budget' for n in FAMILIES]]:
            f = data[(data.group==group)&(data.variant==name)]
            text += f"|{LABELS[group]}|{name}|{fmt(f.accuracy.mean(),100)}|{fmt(f.auroc.mean(),1,4)}|{fmt(f.auprc.mean(),1,4)}|{fmt(f.aurc.mean(),1,5)}|{fmt(f.acceptance.mean(),100)}|{fmt(f.risk.mean(),100)} ({f.risk.notna().sum()}/5)|{fmt(f.correct_acceptance.mean(),100)}|{fmt(f.wrong_acceptance.mean(),100)}|{fmt(f.mean_accounted_macs.mean(),1,0)}/{fmt(f.p95_accounted_macs.mean(),1,0)}|{fmt(f.mean_depth.mean())}|{fmt(f.efficiency_million.mean())}|{int(f.cic_null.sum())}/5|\n"
    text += '\n## 固定开发目标的匹配\n\n'
    text += ('预注册接受目标25/50/75%，风险目标5/10%。门限凸混合、权重和稀释概率仅由开发冻结；'
             '同风险+接受目标先求开发风险可行最大接受率，再以固定概率稀释。所有输入先推理，因此拒绝/稀释不减少已发生计算。'
             '这些诊断门控不继承原生CIC证书。表列开发50%接受、10%风险和联合10%风险/50%接受；全部目标见matching.csv。'
             '测试分布变化会使接受率/风险偏离，不强行用测试分位点配平。\n\n')
    text += '|组|开发目标|策略|开发接受%|开发风险%|测试接受%|测试风险% (有效n)|测试正确接受%|开发可匹配n|\n|---|---|---|---:|---:|---:|---|---:|---:|\n'
    for group in GROUPS:
        for criterion, target in [('acceptance',.5),('risk',.1),('joint_risk_acceptance',.5)]:
            for name in FAMILIES:
                f = matching[(matching.group==group)&(matching.variant==name)&(matching.criterion==criterion)&np.isclose(matching.target,target)]
                dev_acc, count = matching_development_summary(f, criterion)
                text += f"|{LABELS[group]}|{criterion}={target}|{name}|{fmt(dev_acc,100)}|{fmt(f.development_risk.mean(),100)}|{fmt(f.acceptance.mean(),100)}|{fmt(f.risk.mean(),100)} ({f.risk.notna().sum()}/5)|{fmt(f.correct_acceptance.mean(),100)}|{count}/5|\n"
    text += '\n## 同平均MAC与同风险/接受要求的计算量\n\n'
    text += ('预算混合重新独立CIC：共同目标取四个原生策略开发平均总MAC最小值，按冻结ID哈希混合首出口；'
             '有限样本/分布变化使实际开发/测试均值有残差。budget_feasibility.csv中的16个不可达策略（8次运行）'
             '目标比旧评分首出口成本低3MAC，不能称严格等预算。下表保留所有测试残差，不隐去不可达点。\n\n')
    text += '|组|F2预算−F1预算MAC|F3预算−F1预算MAC|F4预算−F1预算MAC|F4预算−F1预算正确接受差pp [95%区间]|\n|---|---:|---:|---:|---|\n'
    for group in GROUPS:
        f = data[data.group==group].set_index(['variant','seed']); b = f.loc['F1-budget']
        differences = [f.loc[n+'-budget'].mean_accounted_macs-b.mean_accounted_macs for n in ['F2','F3','F4']]
        s = statistics((f.loc['F4-budget'].correct_acceptance-b.correct_acceptance).to_numpy()*100)
        text += f"|{LABELS[group]}|{fmt(differences[0].mean())}|{fmt(differences[1].mean())}|{fmt(differences[2].mean())}|{fmt(s['mean'])} [{fmt(s['ci_low'])}, {fmt(s['ci_high'])}]|\n"
    text += ('\n联合风险/接受要求下，只有开发feasible_joint=true的策略才能比较其全队列平均MAC；'
             '任一策略不可行，缺口记不可比，不借其他测试门限补足。joint_requirement_costs.csv保留全部目标、预算和测试残差。'
             'mean/p95周期仅为归档出口条件成本的转移估计；它不能辨识新评分额外周期。MAC不含特征/非线性/访存/哈希全指令，真实MCU与能耗NOT_MEASURED。\n')
    write(ROOT/'reports/P11_Matched_Comparison.md',text)

    text = stats_note+'\n\n|组|比较|AUROC差 [95%区间]|AURC差 [95%区间]|正确接受差pp [95%区间]|\n|---|---|---|---|---|\n'
    for group in GROUPS:
        for contrast in ['F2-F1','F4-F3','F3-F1','F4-F2','F4-F1']:
            cells = []
            for metric in ['auroc','aurc','correct_acceptance']:
                r = effects[(effects.group==group)&(effects.metric==metric)&(effects.contrast==contrast)].iloc[0]
                scale=100 if metric=='correct_acceptance' else 1
                cells.append(f"{fmt(r['mean'],scale,4)} [{fmt(r.ci_low,scale,4)}, {fmt(r.ci_high,scale,4)}] (n={int(r.valid_n)})")
            text += f"|{LABELS[group]}|{contrast}|"+'|'.join(cells)+'|\n'
    text += '\n交互直接计算F4−F3−F2+F1逐种子差中差，不能从“一个显著、另一个不显著”推断交互。全部交互与SD/区间在interaction_summary.csv；同骨干各出口准确率见exit_accuracy.csv。\n'
    append_section(ROOT/'reports/P11_Risk_Score_Analysis.md','## P11-E：冻结后的完整配对分析',text)

    text = '|家族|NULL/55|零接受|经验风险过高|CP界过宽|NULL后缀存在单点可通过数|\n|---|---:|---:|---:|---:|---:|\n'
    for name in FAMILIES:
        f = failure[failure.variant==name]
        text += f"|{name}|{int(f.cic_null.sum())}|{int((f.reason=='zero_accepts').sum())}|{int((f.reason=='empirical_risk').sum())}|{int((f.reason=='cp_bound').sum())}|{int(f.prefix_blocked_with_later_pass.sum())}|\n"
    text += ('\n“后缀可通过”只是诊断性单点上界，不具备已执行固定序列认证资格；未跳过首失败、未按cal/test改门限。'
             'zero_accepts说明pilot固定低分候选在cal中未覆盖任何样本，不能直接归结为整个cal总量不足；'
             'cp_bound可能是可接受前缀计数不足；empirical_risk同时受骨干质量与评分排序影响。'
             'score/cal分布与基础准确率、每个候选计数见原CSV，无法给A–E五种假设分配互斥因果比例。\n\n')
    text += '|组|策略|认证nonNULL|定义测试风险n|测试风险>.10|认证nonNULL但测试零接受|\n|---|---|---:|---:|---:|---:|\n'
    for group in GROUPS:
        for name in FAMILIES:
            f = data[(data.group==group)&(data.variant==name)]
            text += f"|{LABELS[group]}|{name}|{int((~f.cic_null).sum())}/5|{int(f.risk.notna().sum())}/5|{int((f.risk>.1).sum())}|{int((~f.cic_null&f.risk.isna()).sum())}|\n"
    text += '\nnonNULL只是按窗口CP公式的经验结果，真实HAR主体差异与窗口相关性未建立IID假设；多个策略各delta=.05不是家族同时保证。正式部署仍需未暴露数据与独立性设计，不把测试违反当作可以调低标准的理由。\n'
    append_section(ROOT/'reports/P11_CIC_Failure_Analysis.md','## P11-E：后缀机会与测试风险边界',text)

    motion = data[data.group=='motionsense']; main = data[data.variant.isin(FAMILIES)]
    def mean(name, metric): return motion[motion.variant==name][metric].mean()
    def wins(a,b,metric='correct_acceptance',lower=False):
        p = main.pivot(index=['group','seed'],columns='variant',values=metric)
        return int(((p[a]<p[b]) if lower else (p[a]>p[b])).sum())
    score_auc = statistics(paired(data,'motionsense','auroc','F2-F1'))
    interaction = interactions[(interactions.group=='motionsense')&(interactions.metric=='auroc')&(interactions.contrast=='interaction')].iloc[0]
    chosen = selection['selected_family']; f4 = main[main.variant==chosen]
    text = '# P11-E：最终建议与七个核心问题\n\n正式题目：《面向资源受限微控制器的失败感知早退与风险校准选择性推理方法》。\n\n'
    text += ('P11软件解耦、独立CIC、匹配及统计已真实执行。必须首先纠正前提：P10没有新风险评分，历史E1=E2/E3=E4，不能把其变化归因于评分器。'
             'F1–F4才是P11新评分的真正因子实验；F1复现E1，F3与历史E4候选端点差另列。\n\n')
    text += '## Q1：风险评分单独改进是否有效？\n\n'
    text += (f"没有稳定肯定证据。MotionSense F2−F1 AUROC差{score_auc['mean']:.5f}，95%近似配对区间[{score_auc['ci_low']:.5f},{score_auc['ci_high']:.5f}]；"
             f"AURC从{mean('F1','aurc'):.5f}变为{mean('F2','aurc'):.5f}。F2正确接受均值{mean('F2','correct_acceptance')*100:.2f}%对F1 {mean('F1','correct_acceptance')*100:.2f}%，"
             f"但非匹配原生风险从{mean('F1','risk')*100:.2f}%升至{mean('F2','risk')*100:.2f}%。55次运行中F2正确接受仅{wins('F2','F1')}/55高于F1，不能只凭局部接受率增长宣称可靠性提升。\n\n")
    text += '## Q2：路由单独改进是否有效？\n\n'
    text += (f"F3−F1隔离同一旧评分与共同候选规则：MotionSense AUROC {mean('F1','auroc'):.4f}→{mean('F3','auroc'):.4f}，"
             f"AURC {mean('F1','aurc'):.5f}→{mean('F3','aurc'):.5f}，但正确接受{mean('F1','correct_acceptance')*100:.2f}%→{mean('F3','correct_acceptance')*100:.2f}%，"
             f"平均总MAC {mean('F1','mean_accounted_macs'):.0f}→{mean('F3','mean_accounted_macs'):.0f}。F3正确接受高于F1仅{wins('F3','F1')}/55；路由排序局部收益不是完整系统稳定收益。\n\n")
    text += '## Q3：联合是否存在负面交互？\n\n'
    text += (f"交互依指标而异。MotionSense AUROC差中差均值{interaction['mean']:.5f}，区间[{interaction.ci_low:.5f},{interaction.ci_high:.5f}]。"
             '接受率与正确接受率的交互可能为正，因为CIC是离散、可NULL的完整策略门控。不能将所有指标统称负面交互，也不能把当前主体上的差中差外推为普遍机制。完整各组交互见表。\n\n')
    text += '## Q4：AUROC为何未转化为接受率收益？\n\n'
    text += ('AUROC评价整段错误排序，CIC却依赖固定首候选的校准前缀错误数与CP界。路由改变终端类别/出口混合和pilot→cal分数分布；较好的总体排序可能伴随低分前缀样本不足、局部高风险或NULL。'
             '另外历史E4增加1.0端点与F协议不同，E4−F3反映候选范围效应，不能算评分收益。相关HAR窗口及主体分布转移也使窗口公式不能保证测试风险。\n\n')
    text += '## Q5：NULL主要原因？\n\n'
    chosen_fail = failure[failure.variant==chosen]
    text += (f"开发选中{chosen}有{int(chosen_fail.cic_null.sum())}/55次NULL：零接受{int((chosen_fail.reason=='zero_accepts').sum())}、经验风险>.10为{int((chosen_fail.reason=='empirical_risk').sum())}、CP上界过宽{int((chosen_fail.reason=='cp_bound').sum())}。"
             '首项最大，但它是已冻结候选对cal覆盖不足，并非整个校准集必然太少；后缀单点可通过也不能绕过fixed-sequence。详细原始计数与原因边界见CIC报告。\n\n')
    text += '## Q6：哪个组合权衡最好？\n\n'
    text += (f"按预先固定且只读开发数据的规则，全局候选为{chosen}，选择文件在CIC前已冻结；没有按测试改选。"
             f"MotionSense F4的AUROC/AURC={mean('F4','auroc'):.4f}/{mean('F4','aurc'):.5f}、接受率{mean('F4','acceptance')*100:.2f}%、"
             f"正确接受率{mean('F4','correct_acceptance')*100:.2f}%、平均总MAC {mean('F4','mean_accounted_macs'):.0f}，均不构成对F1的全面优势。"
             f"F4正确接受高于F1为{wins('F4','F1')}/55，认证nonNULL {int((~f4.cic_null).sum())}/55，定义测试风险{int(f4.risk.notna().sum())}个，其中{int((f4.risk>.1).sum())}个超过.10；"
             f"测试平均预算超限{int(f4.test_mean_budget_exceeded.sum())}/55。严格等测试风险/接受/周期尚未确认，不存在已证实跨数据稳定最优组合。\n\n")
    text += '## Q7：是否值得进入真实MCU？\n\n'
    text += ('F4可以保留为开发预选、已冻结的工程验证原型，用于检查定点排序、完整策略重新CIC、Flash/SRAM和真实组件开销；'
             '这不是性能升级或可直接可靠部署的证明。新评分较旧增加17参数/68B FP32，理论终端线性MAC从12降至9，但这不等于MCU周期减少，且更深路由的成本远大于3MAC差。'
             '无设备本阶段不宣称实机通过；无未暴露最终队列，当前证据不足以把F4替换原正式P-old参考方案。保留原方案不是按测试改选一个新阈值或策略。\n\n')
    text += '## 交付、边界与后续\n\n'+stats_note+'\n\n'
    text += ('五份报告、六张SVG及PDF/PNG、全部逐种子原始表/配对表/配置/损失和SHA256已保存。'
             '代码仅新增P11模块，骨干/出口/证据头/CP不改；历史P8/P9/P10及其哈希不重写，P8既有索引失配仍保留。'
             '新评分复用原router-fit主体，不能称训练角色完全独立；所有规范test均已历史暴露，没有消耗或伪造新最终队列。\n\n'
             '剩余：新的独立主体/会话最终评估；Q15导出后完整策略重新校准与host/device一致性；新固件64KiB/20KiB地图及栈高水位；真实周期/可选仪器能量。'
             '若继续模型研究须新轮次预注册，不按本次测试结果追调评分、阈值、预算或路由。\n')
    write(ROOT/'reports/P11_Final_Recommendation.md',text)


def save(fig, name, require_matplotlib_panel_alignment):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=TABLES/f'{name}.alignment.json',require_panel_labels=True,strict=True)
    fig.savefig(FIGURES/f'{name}.svg'); fig.savefig(FIGURES/f'{name}.pdf'); fig.savefig(FIGURES/f'{name}.png',dpi=300)
    plt.close(fig)


def paired_figure(data, metric, name, unit, audit, scale=1):
    fig, axes = plt.subplots(1,2,figsize=(183/25.4,120/25.4))
    fig.subplots_adjust(left=.21,right=.98,bottom=.14,top=.85,wspace=.25)
    for k,(contrasts,title) in enumerate([(['F2-F1','F4-F3'],'Score replacement'),(['F3-F1','F4-F2'],'Route replacement')]):
        ax=axes[k]; ax.text(-.02,1.04,chr(97+k),transform=ax.transAxes,weight='bold',fontsize=9,ha='right')
        for j,contrast in enumerate(contrasts):
            color=['#3c78a8','#b65d2d'][j]
            for i,group in enumerate(GROUPS):
                values=paired(data,group,metric,contrast)*scale; valid=values[np.isfinite(values)]
                if not len(valid): continue
                s=statistics(valid); y=i+(j-.5)*.23
                ax.scatter(valid,np.full(len(valid),y),color=color,s=8,alpha=.3,linewidths=0)
                error=[[s['mean']-s['ci_low']],[s['ci_high']-s['mean']]] if len(valid)>1 else None
                ax.errorbar(s['mean'],y,xerr=error,fmt='o' if j==0 else 's',color=color,markersize=3,capsize=2,linewidth=.8)
        ax.axvline(0,color='#bbbbbb',linewidth=.6,zorder=0)
        ax.set(yticks=np.arange(len(GROUPS)),ylim=(len(GROUPS)-.5,-.5),xlabel=title+'\n'+unit)
        ax.set_yticklabels([LABELS[g] for g in GROUPS] if k==0 else [])
        ax.legend([Line2D([],[],color=c,marker=m,linestyle='none') for c,m in [('#3c78a8','o'),('#b65d2d','s')]],contrasts,
                  loc='lower center',bbox_to_anchor=(.5,1.06),ncol=2,frameon=False)
    save(fig,name,audit)


def figures(data, failure, audit):
    matplotlib.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
                               'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
    paired_figure(data,'auroc','P11_AUROC_Comparison','AUROC difference (pp)',audit,100)
    paired_figure(data,'aurc','P11_AURC_Comparison','AURC difference',audit)
    paired_figure(data,'efficiency_million','P11_Correct_Acceptance_Efficiency','Correct accepts per million total MACs',audit)
    for name in ['P11_Risk_Coverage','P11_Risk_Runtime_Pareto']:
        fig,grid=plt.subplots(4,3,figsize=(183/25.4,180/25.4))
        fig.subplots_adjust(left=.09,right=.98,bottom=.10,top=.94,wspace=.36,hspace=.66)
        axes=grid.ravel(); axes[-1].set_visible(False)
        for i,group in enumerate(GROUPS):
            ax=axes[i]; ax.text(-.02,1.075,chr(97+i),transform=ax.transAxes,weight='bold',fontsize=9,ha='right'); ax.set_title(LABELS[group],fontsize=8,pad=7)
            for j,variant in enumerate(FAMILIES):
                f=data[(data.group==group)&(data.variant==variant)].sort_values('seed')
                if name=='P11_Risk_Coverage':
                    curves=[]; common=np.linspace(0,1,101)
                    for seed in f.seed:
                        with np.load(OUT/f'{group}-s{seed}'/'routes.npz',allow_pickle=False) as raw:
                            cov,risk=risk_coverage_curve(raw[f'{variant}_risk_scores'],raw[f'{variant}_route_predictions']!=raw['labels'])
                        assert np.all(np.diff(cov)>0)
                        curves.append(np.interp(common,cov,risk))
                    curves=np.asarray(curves); center=curves.mean(axis=0); sd=curves.std(axis=0,ddof=1)
                    ax.plot(common,center,color=COLORS[variant],linewidth=1)
                    ax.fill_between(common,np.maximum(0,center-sd),np.minimum(1,center+sd),color=COLORS[variant],alpha=.07,linewidth=0)
                    valid=f[f.risk.notna()]; ax.scatter(valid.acceptance,valid.risk,color=COLORS[variant],s=6,linewidths=0)
                else:
                    reference=data[(data.group==group)&(data.variant=='F1')].set_index('seed').mean_accounted_macs
                    ratio=f.set_index('seed').mean_accounted_macs/reference
                    center=f.acceptance.mean(); sd=f.acceptance.std(ddof=1)
                    ax.errorbar(ratio.mean(),center,xerr=ratio.std(ddof=1),yerr=[[min(sd,center)],[min(sd,1-center)]],
                                fmt=['s','^','D','o'][j],color=COLORS[variant],markersize=3,capsize=1.5,linewidth=.7)
                    ax.scatter(ratio.to_numpy(),f.acceptance.to_numpy(),color=COLORS[variant],s=6,alpha=.3,linewidths=0)
            if name=='P11_Risk_Coverage':
                ax.axhline(.1,color='#aaaaaa',linestyle='--',linewidth=.5); ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1])
                if i%3==0: ax.set_ylabel('Selective error risk')
                if i>=8: ax.set_xlabel('Acceptance')
            else:
                ax.axvline(1,color='#cccccc',linewidth=.5); ax.set(ylim=(-.06,1.06),yticks=[0,.5,1]); ax.locator_params(axis='x',nbins=3)
                if i%3==0: ax.set_ylabel('CIC acceptance')
                if i>=8: ax.set_xlabel('Total MAC / F1')
        fig.legend([Line2D([],[],color=COLORS[n],linewidth=1.2) for n in FAMILIES],FAMILIES,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False)
        save(fig,name,audit)
    fig,axes=plt.subplots(1,2,figsize=(183/25.4,120/25.4))
    fig.subplots_adjust(left=.21,right=.98,bottom=.16,top=.84,wspace=.25)
    for k,ax in enumerate(axes): ax.text(-.02,1.04,chr(97+k),transform=ax.transAxes,weight='bold',fontsize=9,ha='right')
    reasons=['zero_accepts','empirical_risk','cp_bound']
    for j,name in enumerate(FAMILIES):
        for i,group in enumerate(GROUPS):
            values=(~data[(data.group==group)&(data.variant==name)].cic_null).astype(float).to_numpy()
            center=values.mean(); sd=values.std(ddof=1)
            axes[0].errorbar(center,i+(j-1.5)*.15,xerr=[[min(sd,center)],[min(sd,1-center)]],fmt=['s','^','D','o'][j],color=COLORS[name],markersize=3,capsize=1.5,linewidth=.7)
        f=failure[failure.variant==name]
        axes[1].plot(np.arange(3),[int((f.reason==r).sum()) for r in reasons],color=COLORS[name],marker=['s','^','D','o'][j],markersize=4,linewidth=.8)
    axes[0].set(yticks=np.arange(len(GROUPS)),yticklabels=[LABELS[g] for g in GROUPS],ylim=(len(GROUPS)-.5,-.5),xlim=(-.06,1.06),xticks=[0,.5,1],xlabel='Non-NULL fraction (5 seeds/group)')
    axes[1].set(xticks=[0,1,2],xticklabels=['Zero\naccepts','Empirical\nrisk','CP\nbound'],ylabel='NULL count (55 runs)',xlabel='First-candidate failure',ylim=(-.5,15.5),yticks=[0,5,10,15])
    fig.legend([Line2D([],[],color=COLORS[n],marker=m) for n,m in zip(FAMILIES,['s','^','D','o'])],FAMILIES,loc='upper center',ncol=4,frameon=False)
    save(fig,'P11_CIC_Certification',audit)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--qa-scripts',type=Path,required=True); args=parser.parse_args()
    sys.path.insert(0,str(args.qa_scripts)); from audit_panel_alignment import require_matplotlib_panel_alignment
    evaluation=read_json(TABLES/'evaluate.json'); calibration=read_json(TABLES/'calibrate.json'); selection=read_json(TABLES/'selection_freeze.json')
    data=pd.read_csv(TABLES/'metrics.csv'); matching=pd.read_csv(TABLES/'matching.csv'); raw_interactions=pd.read_csv(TABLES/'interactions.csv')
    assert len(data)==660 and len(matching)==1760
    effects,interactions=export_statistics(data,raw_interactions); failure,budgets=calibration_summary(calibration)
    reports(data,matching,effects,interactions,failure,budgets,evaluation,selection)
    joint=matching[matching.criterion=='joint_risk_acceptance'].copy(); joint.to_csv(TABLES/'joint_requirement_costs.csv',index=False)
    exits=[dict(group=r['group'],seed=r['seed'],**{f'exit{k+1}_accuracy':v for k,v in enumerate(r['exit_accuracies'])}) for r in evaluation['results']]
    pd.DataFrame(exits).to_csv(TABLES/'exit_accuracy.csv',index=False)
    gate_points=pd.read_csv(TABLES/'gate_points.csv'); gate_points['pareto']=False
    for _,part in gate_points.groupby(['group','seed'],sort=False):
        gate_points.loc[part.index,'pareto']=pareto_mask([dict(risk=None if pd.isna(r.risk) else r.risk,acceptance=r.acceptance,cost=r.mean_accounted_macs) for r in part.itertuples()])
    gate_points.to_csv(TABLES/'pareto_points.csv',index=False)
    figures(data,failure,require_matplotlib_panel_alignment)
    audits=[]
    for pdf in FIGURES.glob('P11_*.pdf'):
        for script,extra in [('audit_pdf_text.py',['--min-pt','5','--json']),('audit_figure_collisions.py',['--json-out',str(TABLES/f'{pdf.stem}.collision.json')])]:
            command=[sys.executable,str(args.qa_scripts/script),str(pdf),*extra]
            result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=dict(os.environ,PYTHONIOENCODING='utf-8'))
            write(TABLES/f'{pdf.stem}.{script}.log',result.stdout+result.stderr); audits.append(dict(command=command,exit_code=result.returncode))
    write_json(TABLES/'figure_qa_execution.json',audits)
    assert all(r['exit_code']==0 for r in audits),'Figure QA needs correction'
    assert read_json(TABLES/'history_before.json')==history_hashes()
    write_json(TABLES/'figure_observations.json',dict(rows=660,matching_rows=1760,groups=11,seeds_per_group=5,
               main_factorial=FAMILIES,historical_E_duplicates_retained=True,undefined_risk=int(data.risk.isna().sum()),
               undefined_auroc=int(data.auroc.isna().sum()),valid_counts='seed_summary/paired_effects/interaction_summary.csv',
               no_downsampling=True,all_other_policies_retained_in_tables=True))
    print('P11 five reports/six SVG-PDF-PNG figures built; all final PDF QA exit0; baseline history unchanged')


if __name__=='__main__': main()
