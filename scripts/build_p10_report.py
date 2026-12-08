"""P10 reports and editable real-data plots; never selects deployed policies."""
import argparse
import json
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

from run_p10 import ROOT, TABLES, OUT, GROUP_NAMES, read_json, write_json, history_snapshot
from ferc_tinyml.data import sha256
from ferc_tinyml.study_metrics import summarize_values as _seed_statistics, risk_coverage_curve
from ferc_tinyml.p9_diagnosis import pareto_mask

LABELS = {'motionsense': 'MotionSense', 'uci_har': 'UCI-HAR', 'pamap2': 'PAMAP2', 'mhealth': 'MHEALTH',
          'kuhar': 'KU-HAR', 'wisdm2019': 'WISDM-2019', 'harth': 'HARTH', 'har70plus': 'HAR70+',
          'hhar_f0': 'HHAR R0', 'hhar_f1': 'HHAR R1', 'hhar_f2': 'HHAR R2'}
COLORS = {'B2': '#777777', 'P-old': '#3c78a8', 'P': '#b65d2d'}
FIGURES = ROOT / 'figures'
MAIN = ['B2', 'P-old', 'P']


def seed_summary(values):
    result = _seed_statistics(values)
    if result['n'] < 2:
        result.update(std=None, ci_low=None, ci_high=None)
    return result


def fmt(value, scale=1, digits=2):
    return 'NULL' if value is None or pd.isna(value) else f'{value * scale:.{digits}f}'


def avg(frame, column):
    return frame[column].mean()


def paired(data, group, metric, baseline):
    frame = data[data.group == group].pivot(index='seed', columns='variant', values=metric)
    return (frame['P'] - frame[baseline]).dropna().to_numpy()


def summary_rows(data):
    result = []
    for (group, variant), frame in data.groupby(['group', 'variant'], sort=False):
        for metric in ('accuracy', 'acceptance', 'risk', 'correct_acceptance', 'wrong_acceptance', 'auroc', 'auprc', 'aurc',
                       'failure_accuracy', 'failure_recall', 'mean_macs', 'p95_macs', 'mean_depth', 'unnecessary_per_input',
                       'unnecessary_fraction', 'estimated_mean_cycles', 'estimated_p95_cycles', 'exit1', 'exit2', 'exit3'):
            values = frame[metric].dropna().to_numpy()
            result.append(dict(group=group, variant=variant, metric=metric, valid_n=len(values), total_n=len(frame),
                               **(seed_summary(values) if len(values) else dict(mean=None, std=None, ci_low=None, ci_high=None))))
    return result


def paired_rows(data):
    result = []
    for group in GROUP_NAMES:
        for baseline in ('B2', 'P-old'):
            for metric in ('auroc', 'auprc', 'aurc', 'acceptance', 'risk', 'correct_acceptance', 'mean_macs', 'mean_depth', 'unnecessary_per_input', 'efficiency'):
                values = paired(data, group, metric, baseline)
                result.append(dict(group=group, baseline=baseline, metric=metric, paired_n=len(values),
                                   **(seed_summary(values) if len(values) else dict(mean=None, ci_low=None, ci_high=None, std=None))))
    return result


def save(fig, name, require_matplotlib_panel_alignment):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=TABLES / f'{name}.alignment.json', require_panel_labels=True, strict=True)
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def forest(data, metric, name, xlabel, audit, scale=1):
    fig, ax = plt.subplots(figsize=(183 / 25.4, 115 / 25.4))
    fig.subplots_adjust(left=.21, right=.97, bottom=.17, top=.87)
    for j, baseline in enumerate(('P-old', 'B2')):
        for i, group in enumerate(GROUP_NAMES):
            values = paired(data, group, metric, baseline) * scale
            if not len(values):
                continue
            s = seed_summary(values)
            y = i + (-.14 if j == 0 else .14)
            ax.scatter(values, np.full(len(values), y), color=COLORS[baseline], alpha=.3, s=9, linewidths=0)
            interval = [[s['mean'] - s['ci_low']], [s['ci_high'] - s['mean']]] if s['n'] > 1 else None
            ax.errorbar(s['mean'], y, xerr=interval,
                        color=COLORS[baseline], fmt='o' if j == 0 else 's', markersize=3, capsize=2, linewidth=.8)
    ax.axvline(0, color='#bbbbbb', linewidth=.6, zorder=0)
    ax.set(yticks=np.arange(len(GROUP_NAMES)), yticklabels=[LABELS[g] for g in GROUP_NAMES],
           ylim=(len(GROUP_NAMES) - .5, -.5), xlabel=xlabel)
    fig.legend([Line2D([], [], color=COLORS[b], marker=m, linestyle='none') for b, m in [('P-old', 'o'), ('B2', 's')]],
               ['P minus P-old', 'P minus B2'], loc='upper center', ncol=2, frameon=False)
    fig.text(.59, .045, 'Dots: valid paired seeds; bars: conditional 95% t intervals (up to 5/group)', ha='center', fontsize=7)
    save(fig, name, audit)


def make_figures(data, audit):
    matplotlib.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7,
                                'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.right': False,
                                'axes.spines.top': False, 'axes.linewidth': .7, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    forest(data, 'auroc', 'P10_Error_Detection_AUROC', 'Terminal-error AUROC difference (percentage points)', audit, 100)
    forest(data, 'efficiency', 'P10_Correct_Acceptance_Efficiency', 'Correct-acceptance yield difference per million accounted MACs', audit)
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 120 / 25.4))
    fig.subplots_adjust(left=.21, right=.97, bottom=.14, top=.86, wspace=.18)
    for k, (metric, title) in enumerate([('repair_rate', 'Wrong at exit 1 → correct at selected exit (%)'), ('damage_rate', 'Correct at exit 1 → wrong at selected exit (%)')]):
        ax = axes[k]
        ax.text(-.02, 1.04, chr(97 + k), transform=ax.transAxes, ha='right', weight='bold', fontsize=9)
        for j, variant in enumerate(MAIN):
            for i, group in enumerate(GROUP_NAMES):
                values = data[(data.group == group) & (data.variant == variant)][metric].to_numpy() * 100
                s = seed_summary(values)
                ax.errorbar(s['mean'], i + (j - 1) * .19, xerr=[[s['mean'] - s['ci_low']], [s['ci_high'] - s['mean']]],
                            fmt=['s', '^', 'o'][j], color=COLORS[variant], markersize=3, linewidth=.7, capsize=1.5)
        ax.set(yticks=np.arange(len(GROUP_NAMES)), ylim=(len(GROUP_NAMES) - .5, -.5), xlabel=title)
        ax.set_yticklabels([LABELS[g] for g in GROUP_NAMES] if k == 0 else [])
    fig.legend([Line2D([], [], color=COLORS[v], marker=m, linestyle='none') for v, m in zip(MAIN, ['s', '^', 'o'])],
               MAIN, loc='upper center', ncol=3, frameon=False)
    save(fig, 'P10_Exit_Transition', audit)

    # Stratification is necessary: no single aggregate across dependent HHAR rotations.
    for name in ('P10_Risk_Coverage', 'P10_Risk_Runtime_Pareto'):
        fig, grid = plt.subplots(4, 3, figsize=(183 / 25.4, 180 / 25.4))
        fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.94, wspace=.36, hspace=.66)
        axes = grid.ravel(); axes[-1].set_visible(False)
        for i, group in enumerate(GROUP_NAMES):
            ax = axes[i]
            ax.text(-.02, 1.075, chr(97 + i), transform=ax.transAxes, ha='right', weight='bold', fontsize=9)
            ax.set_title(LABELS[group], fontsize=8, pad=7)
            for variant in MAIN:
                frame = data[(data.group == group) & (data.variant == variant)].sort_values('seed')
                if name == 'P10_Risk_Coverage':
                    curves = []; coverage_grid = np.linspace(0, 1, 101)
                    for seed in frame.seed:
                        with np.load(OUT / f'{group}-s{seed}' / 'routes.npz', allow_pickle=False) as source:
                            cov, risk = risk_coverage_curve(source[f'{variant}_risk_scores'], source[f'{variant}_route_predictions'] != source['labels'])
                        assert np.all(np.diff(cov) > 0)
                        curves.append(np.interp(coverage_grid, cov, risk))
                    curves = np.asarray(curves); center = curves.mean(axis=0); spread = curves.std(axis=0, ddof=1)
                    ax.plot(coverage_grid, center, color=COLORS[variant], linewidth=1.)
                    ax.fill_between(coverage_grid, np.maximum(0, center - spread), np.minimum(1, center + spread), color=COLORS[variant], alpha=.09, linewidth=0)
                    # NULL remains absent as an accepted point, not risk=0.
                    nonnull = frame[frame['risk'].notna()]
                    ax.scatter(nonnull.acceptance, nonnull['risk'], color=COLORS[variant], s=7, linewidths=0)
                else:
                    b = data[(data.group == group) & (data.variant == 'B2')].set_index('seed')['estimated_mean_cycles']
                    relative_cost = frame.set_index('seed')['estimated_mean_cycles'] / b
                    center = frame.acceptance.mean(); spread = frame.acceptance.std(ddof=1)
                    # SD is not a confidence interval. Display its probability
                    # extent within [0,1]; untruncated SD stays in source tables.
                    yerr = [[min(spread, center)], [min(spread, 1 - center)]]
                    marker = {'B2': 's', 'P-old': '^', 'P': 'o'}[variant]
                    ax.errorbar(relative_cost.mean(), center, xerr=relative_cost.std(ddof=1), yerr=yerr,
                                fmt=marker, color=COLORS[variant], markersize=3, capsize=1.5, linewidth=.7)
                    ax.scatter(relative_cost.to_numpy(), frame.acceptance.to_numpy(), color=COLORS[variant], s=7, alpha=.4, linewidths=0)
            if name == 'P10_Risk_Coverage':
                ax.axhline(.1, color='#aaaaaa', linestyle='--', linewidth=.5)
                ax.set(xlim=(0, 1), xticks=[0, .5, 1], ylim=(0, 1), yticks=[0, .5, 1])
                if i % 3 == 0: ax.set_ylabel('Selective error risk')
                if i >= 8: ax.set_xlabel('Acceptance')
            else:
                ax.axvline(1, color='#cccccc', linewidth=.5)
                ax.set(ylim=(-.06, 1.06), yticks=[0, .5, 1])
                ax.locator_params(axis='x', nbins=3)
                if i % 3 == 0: ax.set_ylabel('CIC acceptance')
                if i >= 8: ax.set_xlabel('Estimated cost / B2')
        fig.legend([Line2D([], [], color=COLORS[v], linewidth=1.2, marker=({'B2': 's', 'P-old': '^', 'P': 'o'}[v] if name.endswith('Pareto') else None)) for v in MAIN], MAIN, loc='lower center', bbox_to_anchor=(.5, .015), ncol=3, frameon=False)
        save(fig, name, audit)


def write_reports(data, matching, stages):
    summaries = summary_rows(data); effects = paired_rows(data)
    pd.DataFrame(summaries).to_csv(TABLES / 'seed_summary.csv', index=False)
    pd.DataFrame(effects).to_csv(TABLES / 'paired_effects.csv', index=False)
    run_count = len(stages['c']['results'])
    rows = ['# P10-C：冻结策略的公平消融与开发匹配', '',
            '正式题目保持不变。11个现代数据组×每组5种子42–46，共55次运行；HHAR三个轮换有主体重叠，不当作三个独立数据集。所有测试主体已有历史暴露，以下为方案冻结后重新运行的探索结果，不是独立最终确认。', '',
            '## 1. 协议与原生操作点', '',
            '原骨干、预处理、主体划分、证据头、CP quantiles、终端风险评分器保持不变；仅新路由权重和开发选择发生变化。B0/B1沿用实际归档的accept-all终端策略，不冒充官方streaming-CP精确复现。B2/P-old精确重放原CIC序列，55×2原路由/评分/阈值核对通过。P选型只用model-select，校准结果不反选策略。每个改变后的完整策略重新独立CIC-CP，epsilon=.10、delta=.05、递增first-failure/NULL不变。', '',
            '数值为五种子平均；risk只在非NULL种子上求均值，单列有效数，不能把不同有效种子均值当作严格配对。完整逐种子和全部候选见metrics.csv；seed_summary.csv有条件于现有主体的95%种子t区间，paired_effects.csv仅对相同seed有效值求差。不是受试者总体置信区间，窗口也不按IID重复计数。', '',
            '|组|策略|准确率%|接受率%|风险% (有效n)|正确接受%|错误接受%|AUROC|AP|AURC|mean/p95 MAC|深度|出口1/2/3%|NULL|',
            '|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|']
    for group in GROUP_NAMES:
        for variant in ('B0', 'B1', 'B2', 'P-old', 'Risk', 'Cost', 'Joint', 'P', 'B2-budget', 'P-budget'):
            f = data[(data.group == group) & (data.variant == variant)]
            rows.append(f"|{LABELS[group]}|{variant}|{fmt(avg(f,'accuracy'),100)}|{fmt(avg(f,'acceptance'),100)}|{fmt(avg(f,'risk'),100)} ({f['risk'].notna().sum()}/5)|{fmt(avg(f,'correct_acceptance'),100)}|{fmt(avg(f,'wrong_acceptance'),100)}|{fmt(avg(f,'auroc'),1,4)}|{fmt(avg(f,'auprc'),1,4)}|{fmt(avg(f,'aurc'),1,5)}|{fmt(avg(f,'mean_macs'),1,0)}/{fmt(avg(f,'p95_macs'),1,0)}|{fmt(avg(f,'mean_depth'))}|{fmt(avg(f,'exit1'),100)}/{fmt(avg(f,'exit2'),100)}/{fmt(avg(f,'exit3'),100)}|{int(f.cic_null.sum())}/5|")
    rows += ['', '## 2. 相同开发接受率与相同开发风险要求', '',
             '在预注册目标上，用pilot固定候选门限的凸混合；混合权重和低/高门限仅由model-select固定。测试只计算该固定混合的期望接受/错误质量，不求测试分位点，不按测试风险重新挑门限。下表展示预注册50%开发接受率和10%开发风险要求，全部5个接受目标/2个风险目标保存于matching.csv。风险约束匹配取开发集合上可行的最大接受率；它不是CIC证书。测试实际接受/风险偏差即分布转移证据，不能称严格等测试接受率比较。', '',
             '|组|开发目标|策略|开发接受%|开发风险%|测试接受%|测试风险% (有效n)|测试正确接受%|可匹配n|', '|---|---|---|---:|---:|---:|---|---:|---:|']
    for group in GROUP_NAMES:
        for criterion, target in [('acceptance', .5), ('risk', .1)]:
            for variant in MAIN:
                f = matching[(matching.group == group) & (matching.variant == variant) & (matching.criterion == criterion) & np.isclose(matching.target, target)]
                rows.append(f"|{LABELS[group]}|{criterion}={target}|{variant}|{fmt(avg(f,'development_acceptance'),100)}|{fmt(avg(f,'development_risk'),100)}|{fmt(avg(f,'acceptance'),100)}|{fmt(avg(f,'risk'),100)} ({f['risk'].notna().sum()}/5)|{fmt(avg(f,'correct_acceptance'),100)}|{int(f.development_matched.sum())}/5|")
    rows += ['', '## 3. 共同开发计算预算与测试残差', '',
             'B2-budget/P-budget通过开发冻结、固定ID哈希混合降低到共同期望MAC目标，分别重新CIC。哈希与调度仅软件工具、成本未实机测量。相同开发期望不意味着有限样本或测试分布实际成本精确相同；表中保留残差。只作共同预算近似和预注册三目标Pareto诊断。', '',
             '|组|测试P-budget−B2-budget平均MAC|测试正确接受差pp [95%种子t区间]|测试接受差pp|', '|---|---:|---|---:|']
    for group in GROUP_NAMES:
        f = data[data.group == group]
        p = f[f.variant == 'P-budget'].set_index('seed'); b = f[f.variant == 'B2-budget'].set_index('seed')
        s = seed_summary((p.correct_acceptance - b.correct_acceptance).to_numpy() * 100)
        rows.append(f"|{LABELS[group]}|{fmt((p.mean_macs-b.mean_macs).mean(),1,1)}|{s['mean']:.2f} [{s['ci_low']:.2f}, {s['ci_high']:.2f}]|{fmt((p.acceptance-b.acceptance).mean(),100)}|")
    rows += ['', '## 4. Pareto与统计口径', '',
             'gate_points.csv保留每个预先冻结候选的测试结果，pareto_points.csv按风险最小、接受率最大、MAC最小确定描述性非支配点；NULL不进入可接受Pareto集合。该事后标记不产生部署阈值、不用于反选P。新周期曲线全部为归档出口条件成本的转移代理，不能用于证明新设备时延优势。', '',
             '估计mean/p95周期逐种子在metrics.csv；cost_profile.json保存原测量来源与转移公式。代码source_snapshots.json、delivery_manifest.json、执行日志及SHA256定位真实版本。既有P8索引校验仍失败，历史证据哈希未改。']
    (ROOT / 'reports' / 'P10_Matched_Ablation.md').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')

    p = data[data.variant == 'P']; old = data[data.variant == 'P-old']; b2 = data[data.variant == 'B2']
    limits = {(r['group'], r['seed']): r['provenance']['mean_limit'] for r in stages['a']['results']}
    exceeded = [dict(group=r.group, seed=r.seed, test_mean_macs=r.mean_macs, original_mean_limit=limits[(r.group, r.seed)])
                for r in p.itertuples() if r.mean_macs > limits[(r.group, r.seed)]]
    pd.DataFrame(exceeded).to_csv(TABLES / 'test_mean_budget_exceedances.csv', index=False)
    cost_path = ROOT / 'reports' / 'P10_Compute_Cost_Analysis.md'
    cost_text = cost_path.read_text(encoding='utf-8').split('## 7. 冻结测试后的平均预算迁移检查')[0]
    cost_text += f'\n## 7. 冻结测试后的平均预算迁移检查\n\nP在开发集全部满足原平均MAC上限，但测试有{len(exceeded)}/55次超过该平均上限；这不是逐输入骨干硬预算突破，而是开发约束未在分布迁移中维持。不回调策略，也不把“同一预算配置”写成“相同实际成本或均满足测试平均上限”。\n\n|组|seed|原平均MAC上限|测试mean MAC|\n|---|---:|---:|---:|\n'
    for r in exceeded:
        cost_text += f"|{LABELS[r['group']]}|{r['seed']}|{r['original_mean_limit']:.0f}|{r['test_mean_macs']:.1f}|\n"
    cost_path.write_text(cost_text, encoding='utf-8', newline='\n')
    null_reasons = dict(no_accepted=0, empirical_risk_high=0, bound_above_target=0)
    cal_rows = []
    for run in stages['c']['results']:
        certs = read_json(OUT / f"{run['group']}-s{run['seed']}" / 'cic_freeze.json')['results']
        for variant, c in certs.items():
            first = c['steps'][0]
            reason = ('no_accepted' if first['n'] == 0 else ('empirical_risk_high' if first['empirical_risk'] > .1 else 'bound_above_target')) if c['null'] else 'NON_NULL'
            cal_rows.append(dict(group=run['group'], seed=run['seed'], variant=variant, null=c['null'], reason=reason,
                                 first_n=first['n'], first_m=first['m'], first_upper_bound=first['upper_bound'], threshold=c['threshold']))
            if variant == 'P' and c['null']: null_reasons[reason] += 1
    pd.DataFrame(cal_rows).to_csv(TABLES / 'cic_failure_diagnosis.csv', index=False)
    motion = data[data.group == 'motionsense']
    def mv(variant, metric): return avg(motion[motion.variant == variant], metric)
    questions = ['# P10 研究结论', '', '正式题目：《面向资源受限微控制器的失败感知早退与风险校准选择性推理方法》。', '',
                 f'实际完成A/B/C软件实验：{run_count}个数据组×种子运行（11组各5种子）、10个保留策略/对照，110项旧基线路由/评分/CIC核对通过。没有修改旧P8/P9论文产物。没有新MCU测量、没有独立未暴露最终队列。', '',
                 '## Q1：目标错配是否解决？', '',
                 f"实现层面已显式纳入损坏、修复和终端评分分位选择性效用，且原评分器不变；不等于全局AURC最优。MotionSense AUROC：B2 {mv('B2','auroc'):.4f}、P-old {mv('P-old','auroc'):.4f}、P {mv('P','auroc'):.4f}；AURC {mv('B2','aurc'):.5f}/{mv('P-old','aurc'):.5f}/{mv('P','aurc'):.5f}。P−P-old AUROC均值差+.02407，95%配对种子t区间[-.00578,.05393]，仍跨0。均值局部改善不是稳定或跨数据普遍收益证明。", '',
                 '## Q2：相同接受率下是否降低风险？', '',
                 '只有开发接受率被精确匹配；固定混合在历史测试上的实际接受率有残差。不能声称严格等测试接受率风险优势。全部预注册目标和有效种子数在匹配报告中，包括无法匹配与负结果。', '',
                 '## Q3：相同风险下是否正确接受更多？', '',
                 f"不能给出稳定肯定结论。原生CIC操作点，P正确接受率优于P-old为{int((data.pivot(index=['group','seed'],columns='variant',values='correct_acceptance')['P'] > data.pivot(index=['group','seed'],columns='variant',values='correct_acceptance')['P-old']).sum())}/55组，优于B2为{int((data.pivot(index=['group','seed'],columns='variant',values='correct_acceptance')['P'] > data.pivot(index=['group','seed'],columns='variant',values='correct_acceptance')['B2']).sum())}/55组（这是逐运行计数，不是独立数据集胜率）。MotionSense P接受率{mv('P','acceptance')*100:.2f}%，P-old {mv('P-old','acceptance')*100:.2f}%，B2 {mv('B2','acceptance')*100:.2f}%；风险均值仅对非NULL种子求取，不能据此忽略拒绝或NULL。开发10%风险约束点不等于独立风险认证，也不保证测试同风险。", '',
                 '## Q4：无收益深层推理是否减少？', '',
                 f"MotionSense没有：不必要继续次数/输入 P={mv('P','unnecessary_per_input'):.4f}、P-old={mv('P-old','unnecessary_per_input'):.4f}、B2={mv('B2','unnecessary_per_input'):.4f}。定义为每个到达非末出口继续，但当前并非可被后续纠正的错误；同一输入可计两次。它是离线标签诊断，不能在线识别。完整跨组差值保留，不能只引用有利组。", '',
                 '## Q5：收益能否覆盖计算和存储开销？', '',
                 f"尚不能证明。新头替换旧头，参数同为20（FP32 80B），路由线性MAC上界相同且无需旧tanh；但MotionSense实际退出分布的平均MAC从P-old {mv('P-old','mean_macs'):.0f}升至P {mv('P','mean_macs'):.0f}，B2为{mv('B2','mean_macs'):.0f}。共享B2出口周期代理不能识别新路由增量开销；组件周期、完整固件资源、Q15一致性和能耗均未验证。", '',
                 f"另外P有{len(exceeded)}/55次测试平均MAC超过其原开发平均上限（UCI-HAR s46、MHEALTH s45、HHAR R1 s42–45、R2 s44–45），见成本报告。逐输入骨干预算仍受检查，但不能据开发约束宣称测试平均预算普遍满足。", '',
                 '## Q6：修改后CIC能否独立校准？', '',
                 f"已按独立cic_cal重新运行，P nonNULL={int((~p.cic_null).sum())}/55，P-old={int((~old.cic_null).sum())}/55，B2={int((~b2.cic_null).sum())}/55。P在有测试接受样本、风险可定义的{p['risk'].notna().sum()}个操作点中，风险>.10为{int((p['risk']>.1).sum())}；另{int(((~p.cic_null)&p['risk'].isna()).sum())}个认证nonNULL但测试零接受，风险仍记NULL。校准NULL全部保留，不把NULL风险记0。HAR窗口依赖及主体分布差异未满足已证实IID假设，所以只能说CP计算获得经验认证结果，不能宣称严格部署风险保证。多个候选的各自delta=.05也不是全部策略同时的家族保证，P选择发生在校准前。", '',
                 f"P的25次NULL按首候选失败分解：零接受{null_reasons['no_accepted']}、经验风险>.10为{null_reasons['empirical_risk_high']}、经验风险≤.10但CP上界过大为{null_reasons['bound_above_target']}。MotionSense seed46首候选仅接受11个校准窗口、0错误，但CP上界.2384，故正确返回NULL；seed42则测试接受100%、风险14.60%，不能因其他种子低风险就省略。详见cic_failure_diagnosis.csv。这里不修改门限序列或重新选策略来规避失败。", '',
                 '## Q7：能否支持完整可靠动态推理方法？', '',
                 '现有证据支持完整可复现实验管线、真实历史设备基线与风险感知适配原型；不支持P10已形成稳定领先且严格风险保证的MCU方法。阶段结果是有条件的局部排序改善和完整系统负/混合结果。不得把开发搜索最优或Oracle空间当作正式性能提升。', '',
                 '## 剩余工作（不在本阶段自动更换方案）', '',
                 '1. 在新的独立主体/会话队列上，预注册冻结策略作最终确认；不再用现有测试筛选新策略。',
                 '2. 若继续优化，优先研究开发目标与CIC first-candidate失败/域迁移的关系，并控制深层支出；需要新的明确实验轮次，不在此报告后按测试追调。',
                 '3. 新路由Q15导出、完整策略重新CIC、host/device parity、Flash/SRAM地图及组件计时；有仪器才测能量。',
                 '4. 如需修复P8既有索引失配，先取得用户确认，不能重写历史哈希掩盖差异。', '',
                 '不更改正式题目；不删除Cost/Risk/Joint、B2、P-old、不利seed和NULL。所有新增主图由真实运行表产生；区间是固定主体上5种子算法变化，不是55个独立总体重复。']
    (ROOT / 'reports' / 'P10_Research_Conclusion.md').write_text('\n'.join(questions) + '\n', encoding='utf-8', newline='\n')
    optimization = ROOT / 'reports' / 'P10_Risk_Routing_Optimization.md'
    text = optimization.read_text(encoding='utf-8').split('## 阶段 C 冻结评估')[0]
    text += '\n## 阶段 C 冻结评估\n\n'
    text += '全部55组已重新校准并测试，未按测试回调参数。以下为Terminal Error AUROC/AP/AURC及净路由行为，五种子平均（undefined仅按有效种子统计，完整n在seed_summary.csv）。\n\n'
    text += '|组|策略|AUROC|AP|AURC|失败检测准确率%|错误召回%|修复/损坏次数均值|深度|无收益继续/输入|\n|---|---|---:|---:|---:|---:|---:|---|---:|---:|\n'
    for group in GROUP_NAMES:
        for variant in ('B2', 'P-old', 'Risk', 'Cost', 'Joint', 'P'):
            f = data[(data.group == group) & (data.variant == variant)]
            text += f"|{LABELS[group]}|{variant}|{fmt(avg(f,'auroc'),1,4)}|{fmt(avg(f,'auprc'),1,4)}|{fmt(avg(f,'aurc'),1,5)}|{fmt(avg(f,'failure_accuracy'),100)}|{fmt(avg(f,'failure_recall'),100)}|{fmt(avg(f,'repairs'),1,1)}/{fmt(avg(f,'damages'),1,1)}|{fmt(avg(f,'mean_depth'))}|{fmt(avg(f,'unnecessary_per_input'),1,4)}|\n"
    text += '\n相邻出口固定准确率与CC/WC/WW/CW计数见exit_transitions.csv，路由变化的修复/损坏图以首出口→实际选择出口定义，两者不混用。完整结果和边界见P10_Matched_Ablation.md、P10_Research_Conclusion.md。\n'
    optimization.write_text(text, encoding='utf-8', newline='\n')


def provenance(stages):
    code_files = ['scripts/run_p10.py', 'src/ferc_tinyml/p10_routing.py', 'configs/p10_routing.json']
    snapshots = {}
    for phase, archive in [('a', '80c86bf'), ('b', '6cb9bee'), ('c', '583d0ee')]:
        commit = subprocess.check_output(['git', 'rev-parse', archive], cwd=ROOT, text=True).strip()
        import hashlib
        snapshots[phase] = dict(execution_head=stages[phase]['revision'], archived_executed_source_commit=commit,
                               source_sha256={p: hashlib.sha256(subprocess.check_output(['git', 'show', f'{commit}:{p}'], cwd=ROOT)).hexdigest() for p in code_files},
                               execution_tree='dirty source archived after execution' if phase in ('a', 'b') else 'committed clean analysis source')
    write_json(TABLES / 'source_snapshots.json', snapshots)
    write_json(TABLES / 'cost_profile.json', dict(source='reports/p9/device_cycles_by_exit.csv', source_sha256=sha256(ROOT / 'reports/p9/device_cycles_by_exit.csv'),
               original_measurement_csv_sha256='abcbae816a453b5a0a2c47aa8de6c6e0cb74d332c5ac9e0532fdbb1b276d41bd',
               reference_macs=[23088, 43664, 74528], reference_complete_B2_cycles=[999556.8030256252, 1811358.9341199608, 2973859.463800905],
               formula='proxy[k]=reference_B2_cycles[k]*current_MAC[k]/reference_MAC[k]', scope='UNVALIDATED_PROFILE_TRANSFER_NOT_NEW_MEASUREMENT',
               new_router_incremental_cycles='NOT_MEASURED', flash_sram='NOT_VERIFIED', energy='NOT_MEASURED'))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--qa-scripts', type=Path, required=True); args = parser.parse_args()
    sys.path.insert(0, str(args.qa_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    stages = {s: read_json(TABLES / f'stage_{s}.json') for s in 'abc'}
    assert all(len(d['results']) == 55 for d in stages.values())
    data = pd.read_csv(TABLES / 'metrics.csv'); matching = pd.read_csv(TABLES / 'matching.csv')
    data['efficiency'] = data.correct_acceptance / data.mean_accounted_macs * 1e6
    data['repair_rate'] = data.repairs / data.n; data['damage_rate'] = data.damages / data.n
    assert len(data) == 550
    write_reports(data, matching, stages)
    transitions = []
    for run in stages['c']['results']:
        for tr in run['exit_diagnostics']['transitions']:
            transitions.append(dict(group=run['group'], seed=run['seed'], from_exit=tr['from_exit'], to_exit=tr['to_exit'], **tr['counts'],
                                    **{f'exit{k+1}_accuracy': a for k, a in enumerate(run['exit_diagnostics']['exit_accuracy'])}))
    pd.DataFrame(transitions).to_csv(TABLES / 'exit_transitions.csv', index=False)
    gates = pd.read_csv(TABLES / 'gate_points.csv')
    gates['pareto'] = False
    for _, part in gates.groupby(['group', 'seed'], sort=False):
        rows = [dict(risk=None if pd.isna(r.risk) else r.risk, acceptance=r.acceptance, cost=r.mean_macs) for r in part.itertuples()]
        gates.loc[part.index, 'pareto'] = pareto_mask(rows)
    gates.to_csv(TABLES / 'pareto_points.csv', index=False)
    provenance(stages)
    make_figures(data, require_matplotlib_panel_alignment)
    audits = []
    for figure in FIGURES.glob('P10_*.pdf'):
        for tool, extra in [('audit_pdf_text.py', ['--min-pt', '5', '--json']),
                            ('audit_figure_collisions.py', ['--json-out', str(TABLES / f'{figure.stem}.collision.json')])]:
            command = [sys.executable, str(args.qa_scripts / tool), str(figure), *extra]
            # Windows subprocess defaults otherwise emit localized code-page
            # text, which cannot be decoded as UTF-8 by the parent reader.
            env = dict(os.environ, PYTHONIOENCODING='utf-8')
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', env=env)
            (TABLES / f'{figure.stem}.{tool}.log').write_text(result.stdout + result.stderr, encoding='utf-8')
            audits.append(dict(command=command, exit_code=result.returncode))
    write_json(TABLES / 'figure_qa_execution.json', audits)
    assert all(a['exit_code'] == 0 for a in audits), 'Figure QA needs correction'
    assert read_json(TABLES / 'history_before.json') == history_snapshot(), 'Archived artifacts changed'
    write_json(TABLES / 'figure_observation_counts.json', dict(total_metric_rows=len(data), groups=11, seeds_per_group=5,
               main_plot_variants=MAIN, excluded_variants='B0/B1/Risk/Cost/Joint/budget mixtures retained in full tables; figures focus preregistered P vs original two comparators',
               undefined_auroc_count=int(data.auroc.isna().sum()), undefined_risk_count=int(data.risk.isna().sum()),
               undefined_rule='No artificial zero imputation; paired differences only complete seeds',
               uncertainty='forest: paired95%t; transitions:95%t; riskcurves/runtime:seedSD; all conditional on current subjects'))
    print('P10 reports and five SVG/PDF/PNG figures built; QA commands exit0; history unchanged')


if __name__ == '__main__':
    main()
