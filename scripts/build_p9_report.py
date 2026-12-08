"""Build P9 figures and a Chinese diagnostic report from executed results only."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ferc_tinyml.data import sha256

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'reports' / 'p9'
FIGURES = ROOT / 'figures'
LABELS = {'motionsense': 'MotionSense', 'uci_har': 'UCI-HAR (M4C)', 'pamap2': 'PAMAP2',
          'mhealth': 'MHEALTH', 'kuhar': 'KU-HAR', 'wisdm2019': 'WISDM-2019',
          'harth': 'HARTH', 'har70plus': 'HAR70+', 'hhar_f0': 'HHAR R0',
          'hhar_f1': 'HHAR R1', 'hhar_f2': 'HHAR R2', 'wisdm_legacy': 'WISDM (legacy)'}
COLORS = ['#6b7280', '#0072b2', '#8c6bb1', '#d55e00']


def avg(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def fmt(value, scale=1, digits=2):
    return 'NULL' if value is None else f'{value * scale:.{digits}f}'


def group_runs(records, group):
    return [r for r in records if r['group'] == group]


def route_values(records, group, variant, metric):
    return [row[metric] for r in group_runs(records, group) for row in r['routes'] if row['variant'] == variant]


def ranking_values(records, group, variant, exit_index, target, metric='auroc', population='all'):
    return [row[target][metric] for r in group_runs(records, group) for row in r['ranking']
            if row['variant'] == variant and row['exit'] == exit_index and row['population'] == population and row[target] is not None]


def points(ax, y, values, color, marker='o', offset=0):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return
    # All five seed observations are shown. Offsets separate coincident marks only.
    jitter = np.linspace(-.055, .055, len(values))
    ax.scatter(values, y + offset + jitter, s=10, color=color, alpha=.45, linewidths=0)
    ax.errorbar(np.mean(values), y + offset, xerr=np.std(values, ddof=1) if len(values) > 1 else 0,
                fmt=marker, color=color, markersize=4, capsize=2, linewidth=.8)


def layout(count=2):
    fig, axes = plt.subplots(1, count, figsize=(183 / 25.4, 118 / 25.4), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=.22 if count == 2 else .15, right=.98, bottom=.15, top=.83, wspace=.22 if count == 2 else .28)
    for i, ax in enumerate(axes):
        ax.text(-.02, 1.045, chr(97 + i), transform=ax.transAxes, weight='bold', fontsize=9, ha='right', va='bottom')
        ax.spines[['right', 'top']].set_visible(False)
    return fig, axes


def save_figure(fig, name, audit):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    audit(fig, json_out=TABLES / f'{name}.alignment.json', require_panel_labels=True, strict=True)
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def figures(records, matched, device, audit):
    matplotlib.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 8,
                               'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                               'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .7})
    groups = list(LABELS)
    fig, axes = layout()
    markers = ['o', 's', '^', 'D']
    for k, ax in enumerate(axes):
        for i, group in enumerate(groups):
            for j, key in enumerate(('CC', 'WC', 'WW', 'CW')):
                values = [100 * r['exit_diagnostics']['transitions'][k]['fractions'][key] for r in group_runs(records, group)]
                points(ax, i, values, COLORS[j], markers[j], (j - 1.5) * .14)
        ax.set(yticks=np.arange(len(groups)), ylim=(len(groups) - .5, -.5), xlim=(-2, 102),
               xlabel=f'Exit {k + 1} to {k + 2}: fraction of windows (%)')
        ax.set_yticklabels([LABELS[g] for g in groups] if k == 0 else [])
        ax.set_xticks([0, 25, 50, 75, 100])
    fig.legend([Line2D([], [], color=c, marker=m, linestyle='none') for c, m in zip(COLORS, markers)],
               ['Correct to correct', 'Wrong to correct', 'Wrong to wrong', 'Correct to wrong'],
               loc='upper center', bbox_to_anchor=(.56, .99), ncol=2, frameon=False)
    save_figure(fig, 'P9_Exit_Transition', audit)

    fig, axes = layout()
    for i, group in enumerate(groups):
        points(axes[0], i, [100 * v for v in route_values(records, group, 'P', 'oracle_gap')], '#0072b2')
        for k, color in [(1, '#0072b2'), (2, '#d55e00')]:
            b = ranking_values(records, group, 'B2', k, 'gain')
            p = ranking_values(records, group, 'P', k, 'gain')
            values = [pv - bv for bv, pv in zip(b, p) if bv is not None and pv is not None]
            points(axes[1], i, values, color, 'o' if k == 1 else 's', -.11 if k == 1 else .11)
    for k, ax in enumerate(axes):
        ax.set(yticks=np.arange(len(groups)), ylim=(len(groups) - .5, -.5))
        ax.set_yticklabels([LABELS[g] for g in groups] if k == 0 else [])
        ax.axvline(0, linewidth=.6, color='#bbbbbb', zorder=0)
    axes[0].set_xlabel('Label-informed Oracle minus P accuracy (pp)')
    axes[1].set_xlabel('Recoverable-error AUROC difference (P - B2)')
    fig.legend([Line2D([], [], color=c, marker=m, linestyle='none') for c, m in [('#0072b2', 'o'), ('#d55e00', 's')]],
               ['Exit 1 (all windows)', 'Exit 2 (all windows)'], loc='upper center', bbox_to_anchor=(.67, .97), frameon=False, ncol=2)
    save_figure(fig, 'P9_Routing_Accuracy', audit)

    # The two left panels expose actual test mismatch at the same development target.
    fig, axes = layout(3)
    selected = matched[(matched['criterion'] == 'acceptance') & np.isclose(matched['target'], .8)]
    for i, group in enumerate(groups):
        frame = selected[selected['group'] == group]
        for j, metric in enumerate(('acceptance', 'risk')):
            pivot = frame.pivot(index='seed', columns='variant', values=metric)
            values = (pivot['P'] - pivot['B2']).dropna().to_numpy() * 100
            points(axes[j], i, values, '#0072b2' if j == 0 else '#d55e00')
    for j in range(2):
        axes[j].set(yticks=np.arange(len(groups)), ylim=(len(groups) - .5, -.5))
        axes[j].set_yticklabels([LABELS[g] for g in groups] if j == 0 else [])
        axes[j].axvline(0, color='#bbbbbb', linewidth=.6, zorder=0)
    axes[0].set_xlabel('Test acceptance difference\nP - B2 (pp)')
    axes[1].set_xlabel('Test accepted-error difference\nP - B2 (pp)')
    offsets = {'B0': (5, 18), 'B1': (9, -7), 'B2': (9, -16), 'P': (9, 11), 'full': (-20, -17)}
    for _, row in device.iterrows():
        mode = row['mode']
        color = '#d55e00' if mode == 'P' else '#0072b2' if mode == 'B2' else '#777777'
        axes[2].scatter(row['mean_cycles'] / 1e6, row['risk'] * 100, s=row['acceptance'] * 45,
                        color=color, marker='D' if mode == 'P' else 'o')
        axes[2].annotate(f"{mode}\n{row['acceptance'] * 100:.1f}%", (row['mean_cycles'] / 1e6, row['risk'] * 100),
                         xytext=offsets[mode], textcoords='offset points', fontsize=7)
    axes[2].set(xlabel='Measured mean MCU cycles\n(millions)', ylabel='Accepted error (%)', xlim=(1.1, 3.1), ylim=(3.5, 18))
    axes[2].set_xticks([1.2, 2.0, 2.8])
    axes[2].set_yticks([5, 10, 15])
    fig.text(.39, .96, 'a-b: development acceptance target = 80%; test rates are not forced equal', ha='center', fontsize=7)
    fig.text(.82, .91, 'Q15 seed 42; labels show acceptance', ha='center', fontsize=7)
    save_figure(fig, 'P9_Risk_Coverage_Runtime', audit)


def report(records, matched, device):
    manifest = json.loads((TABLES / 'manifest.json').read_text())
    motion = group_runs(records, 'motionsense')
    device_info = json.loads((TABLES / 'device_diagnosis.json').read_text())
    transitions = {key: sum(r['route_transition'][key] for r in motion) for key in motion[0]['route_transition']}
    oracle = avg([r['exit_diagnostics']['oracle']['accuracy'] for r in motion])
    p_accuracy = avg(route_values(records, 'motionsense', 'P', 'accuracy'))
    b_terminal = avg([r['terminal_ranking']['B2']['auroc'] for r in motion])
    p_terminal = avg([r['terminal_ranking']['P']['auroc'] for r in motion])
    lines = [
        '# P9：EEFP 路由失败原因分析', '',
        '项目：FERC-TinyML。论文题目固定为《面向资源受限微控制器的失败感知早退与风险校准选择性推理方法》。', '',
        '状态：软件诊断完成；新增 MCU 组件计时未测。仅诊断，未修改主算法、训练权重、原阈值、CIC 风险目标或论文稿件。', '',
        '## 结论与三个核心问题', '',
        f'**Q1：当前适配路由为什么没有稳定改善 B2？** 并非完全识别不了可纠正错误：MotionSense 第一出口的全窗口可纠正错误 AUROC 从 '
        f"{fmt(avg(ranking_values(records, 'motionsense', 'B2', 1, 'gain')), digits=4)} 增至 "
        f"{fmt(avg(ranking_values(records, 'motionsense', 'P', 1, 'gain')), digits=4)}。但路由训练目标是成本加权的准确率收益，pilot 选择准则也是总体准确率和 MAC，"
        '未直接优化最终接受样本错误率。改变退出位置后，终端错误分布与排序也随之改变。', '',
        f'MotionSense 五种子终端错误检测 AUROC 从 {b_terminal:.4f} 降至 {p_terminal:.4f}，其中 4/5 种子下降。'
        f'在相同 4,698 个窗口的五次种子评估中，P 修复 {transitions["repaired"]} 次、损坏 {transitions["damaged"]} 次，'
        f'仍接受 {transitions["accepted_damaged"]} 次新损坏预测和 {transitions["accepted_persistent_errors"]} 次持续错误。'
        f'标签发生变化共 {transitions["changed_predictions"]} 次；正确性状态改变为修复加损坏，共 {transitions["repaired"] + transitions["damaged"]} 次。两者不可混称。', '',
        '**Q2：风险排序、收益估计和 MCU 开销各起什么作用？** 直接观察支持两个不同瓶颈：终端风险排序和路由目标对最终选择性风险的错配，解释可靠性未改善；'
        '路由的收益/成本模型只计线性 MAC，遗漏特征构造、熵、整数除法、查表等实际成本，不能保证 MCU 周期下降。'
        '第一出口的收益排序小幅改善，说明不能把全部失败归为“EEFP 排序完全无效”。固定阈值下的召回、第二出口能力及域间变化见下表。'
        '这是对冻结系统的诊断关联，尚不能给三类原因分配因果百分比。', '',
        '**MCU 独立证据：**归档完整 Q15 策略显示 P 相对 B2 平均周期 +0.98%、p95 +4.04%、接受率 +0.66 pp、接受错误率 +0.62 pp'
        '（按两位小数显示值相减可得 +0.63 pp；原始未舍入差为约 +0.6247 pp）。'
        '第一出口同出口完整策略差值可为负，第二、三出口为正；因此总周期差不能全部解释成一个固定 EEFP 常数开销。'
        '没有新设备测量，纯 EEFP、逐层/逐出口组件周期均为 NOT_MEASURED。', '',
        f'**Q3：Oracle 空间是否足够？** MotionSense 当前 P 准确率均值 {p_accuracy*100:.2f}%，标签知情的全出口 Oracle 为 {oracle*100:.2f}%，'
        f'相差 {(oracle-p_accuracy)*100:.2f} pp，说明路由仍有非零理论空间，值得在开发数据上继续研究。'
        '但 Oracle 使用真实标签和未来出口，是不可部署的诊断上界，不是可实现提升预测，更不证明相同选择性风险或真实 MCU 周期下有同样收益。'
        'KU-HAR 的整体 Oracle 也很低，HHAR 的低绝对准确率和大量 NULL 提示部分数据集还受共同骨干限制。', '',
        '## 1. 范围、协议与可追溯性', '',
        '共 60 个冻结模型／路由重复：MotionSense、UCI-HAR 最新 M4C、PAMAP2、MHEALTH、KU-HAR、WISDM-2019、HARTH、HAR70+、HHAR 三轮换，'
        '各 seeds 42–46；另有旧 WISDM P6 seeds 0–4。无重训或测试集阈值搜索。UCI M4C 原本就重用了已暴露测试队列，本阶段及其他历史回放均属探索诊断。', '',
        '每组重新加载其原始 INT8 导出、正确版本路由器、归一化与主体划分，先仅提取 model-select 数据并保存诊断阈值冻结文件，'
        '再提取所有测试出口并核对归档。60/60 组的预测、退出位置和接受事件核对通过；现代协议 MAC 逐条一致，终端评分绝对容差 1e-6。'
        '旧 WISDM 使用原 106 参数历史 top-k MLP，未混用新版九维分数修正器。', '',
        f'现代协议共有 {sum(not r["legacy_router"] and not r["eefp_active"] for r in records)} 组关闭修正并回退 B2。这些组的 P 行为按实际基础路由计算；'
        '另存 raw_gain_probability 只描述未激活候选修正头，不能归因于已部署 P 的行为。', '',
        '风险始终为接受样本中单标签错误率；零接受风险记 NULL。真实 HAR 重叠窗口非 IID；5 个种子重复使用同一测试主体，不能视为独立人员或独立窗口。'
        '图中显示全部种子和均值 ± 一倍种子标准差，未作显著性或有限样本风险保证声明。', '',
        '## 2. 原始 EEFP 与项目实现核对', '',
        '官方原文：[Kubaty 等，ICML 2026](https://proceedings.mlr.press/v306/kubaty26a.html)，'
        '[官方代码](https://github.com/gmum/rethinking-calibration-for-eenns)。原文 §4.1 式(2)区分停止目标，§4.2 式(3–4)给出 meta-classifier，§4.3 式(5)定义停止目标 AUROC。', '',
        '| 项目 | 原文/官方代码 | 当前主实验适配器 |', '|---|---|---|',
        '| 停止目标 | 当前正确，或所有后续出口均错误；全错样本也应停止 | 当前错误且未来收益减去归一化成本惩罚后仍为正，才继续 |',
        '| 分数模型 | top-k 分类置信度及已访问出口历史的 MLP，直接预测停止概率 | 九维证据/集合/预算特征，每个非末出口一个线性头 |',
        '| 在线决策 | 停止概率大于阈值则退出 | 基础非符合分数 + 0.25×tanh(logit)，截断后大于阈值才继续 |',
        '| 类别信息 | 主实验常用 k=5；当前出口 top-k 对齐历史 | 汇总不确定性和 top1-top2 间隔；没有完整 top-k 类别历史 |',
        '| 目标与开销 | 原停止目标不区分纠正在下一出口还是最深出口 | 成本权重由历史 pilot 选择，仅使用解析 MAC，非实测周期 |',
        '| 最终拒识 | EEFP 的停止不等于预测正确或风险认证 | 路由结束后，独立终端风险评分及 CIC 执行接受/拒绝 |',
        '| 实现称谓 | 原始 EEFP 定义及独立 meta-model | **EEFP-inspired cost-aware adaptation**；非原算法精确复现 |', '',
        '旧 P3/P6 的 106 参数 top-k/历史 MLP 另作适配，虽停止标签与官方一致，但输入证据概率、网络规模及 MCU 任务不同。'
        '当前主实验两非末出口线性头共 20 参数，终端评分器另有 13 参数，不能继续把当前路由器写作原来的 106 参数模型。', '',
        '本次重新执行未改写的官方关键函数 smoke：8 种三出口正确性组合标签精确一致，AUROC 与原函数一致，官方 MLP 执行一次真实优化步骤；退出码 0。'
        '这只核验关键函数，不是完整视觉基准复现。固定官方 commit `c87113e7ab5a5813d0dc3c0c251bb77c859f52c0`，MIT 许可，'
        '归档 ZIP SHA256 `8a056a3de29583328bf380d5984d2d0d0ee49748dd7b4796b92a3246e5ca33ac`；论文 PDF SHA256 '
        '`27ade37f061fc7be2c292be273e30da01ebef76283faeaa1647e8372c49a3641`。日志：`reports/p9_official_smoke.log`。', '',
        '## 3. 各出口准确率、转换与 Oracle', '',
        '下表为五种子算术均值，单位 %；Oracle 只允许预算可达出口，选择最早正确出口，全错时选择最便宜出口。', '',
        '| 数据组 | 出口1 | 出口2 | 出口3 | B2路由 | P路由 | Oracle | Oracle−P (pp) |', '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for g in LABELS:
        rr = group_runs(records, g)
        acc = np.mean([r['exit_diagnostics']['exit_accuracy'] for r in rr], axis=0)
        lines.append('| ' + ' | '.join([LABELS[g], *[fmt(v, 100) for v in acc], fmt(avg(route_values(records, g, 'B2', 'accuracy')), 100),
                     fmt(avg(route_values(records, g, 'P', 'accuracy')), 100), fmt(avg([r['exit_diagnostics']['oracle']['accuracy'] for r in rr]), 100),
                     fmt(avg(route_values(records, g, 'P', 'oracle_gap')), 100)]) + ' |')
    lines += ['', '完整 CC/WC/WW/CW 计数和分母见 `reports/p9/exit_transitions.csv`；每组每种子的全部出口标签与证据位于 '
              '`results/p9-eefp-diagnosis/<数据组>-s<seed>/all_exit_predictions.npz`，SHA256 见对应 diagnosis.json。', '',
              '另计算同平均解析 MAC 下的标签知情 Oracle：从首出口开始，按修复一个错误所需的最小额外 MAC 排序分配预算。'
              '每组的实际消耗不超过其 B2 或 P 均值预算；不计 Oracle 自身开销，因而是乐观诊断上界。原始数值保存在总 JSON 的 `mean_budget_oracle`。', '',
              '## 4. 失败预测与可纠正错误判断', '',
              '普通失败 AUROC 的正类是当前错误；可纠正错误 AUROC 的正类是当前错误且可达未来出口存在正确结果。两者不同于原始 EEFP 的停止目标 AUROC。'
              '下表在相同全窗口总体上比较，避免两种路由的到达样本不同；到达出口总体、AUPRC（average precision）、固定阈值 FPA、错误召回率、'
              '可纠正错误召回率、原始 gain 概率及成本目标指标全部保留在 `reports/p9/ranking_metrics.csv`。单类别 AUROC 返回 NULL。', '',
              '| 数据组 | 失败AUROC E1 B2/P | 失败AUROC E2 B2/P | 可纠正AUROC E1 B2/P | 可纠正AUROC E2 B2/P |', '|---|---|---|---|---|']
    for g in LABELS:
        cells = [LABELS[g]]
        for target, k in [('failure', 1), ('failure', 2), ('gain', 1), ('gain', 2)]:
            cells.append('/'.join(fmt(avg(ranking_values(records, g, v, k, target)), digits=4) for v in ('B2', 'P')))
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'FPA 在本报告中明确区分“当前错误二分类准确率”和“应继续计算二分类准确率”。决策阈值使用原冻结路由阈值；'
              '原始 gain 概率另用预先固定 0.5。成本加权二元目标不是期望正确率增益大小，也不是校准后的收益概率；类别加权 BCE 进一步改变其概率解释。'
              '停止目标严格使用全部未来出口的原定义；单类总体的 AUROC/AP 均记 NULL。', '',
              '下表补充实际到达出口的 P 判断指标，E1/E2 以斜线分开，百分比单位；FPA 专指“当前错误”的二分类准确率。', '',
              '| 数据组 | 失败FPA E1/E2 (%) | 错误检测召回 E1/E2 (%) | 可纠正错误召回 E1/E2 (%) | 可纠正错误AP E1/E2 |', '|---|---|---|---|---|']
    for g in LABELS:
        cells = [LABELS[g]]
        for target, metric, scale in [('failure', 'accuracy', 100), ('failure', 'recall', 100), ('gain', 'recall', 100), ('gain', 'auprc_ap', 1)]:
            cells.append('/'.join(fmt(avg(ranking_values(records,g,'P',k,target,metric,population='reached')), scale, 3 if scale == 1 else 2) for k in (1,2)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '## 5. 计算量、退出位置与无效深推理', '',
              'MAC 是解析线性运算口径，包含之前已执行的出口头；full-depth 只使用末头的 final-only 对照另有口径，不能混写。', '',
              '| 数据组 | 三出口累计MAC | P均值MAC | B2/P平均深度 | P出口1/2/3比例 (%) | E1/E2不必要继续比例 (%) |', '|---|---|---:|---|---|---|']
    for g in LABELS:
        rr = group_runs(records, g)
        c = rr[0]['exit_diagnostics']['costs_macs']
        usage = '/'.join(fmt(avg(route_values(records, g, 'P', f'exit{k}_fraction')), 100) for k in (1, 2, 3))
        unnecessary = '/'.join(fmt(avg(route_values(records, g, 'P', f'exit{k}_unnecessary_fraction_of_continued')), 100) for k in (1, 2))
        depth = '/'.join(fmt(avg(route_values(records, g, v, 'mean_exit_depth')), digits=3) for v in ('B2', 'P'))
        lines.append(f'| {LABELS[g]} | {"/".join(str(int(v)) for v in c)} | {fmt(avg(route_values(records,g,"P","mean_macs")),digits=1)} | {depth} | {usage} | {unnecessary} |')
    lines += ['', '“不必要继续”分母为该出口实际继续的样本，分子为当前已正确或未来均无法纠正的样本；仅按事后准确率收益定义，'
              '并未评估进一步计算能否改善风险分数。各出口增量 MAC 可由相邻累计值相减得到；EEFP 线性头每次 9 MAC。'
              '沿用原归档的计入 MAC 口径，还未计入新版终端风险评分器的 12 次线性乘加、特征、偏置、非线性和整数除法；不能当作全指令成本。', '',
              '## 6. 匹配比较与 Pareto：已完成部分和边界', '',
              '保持各自原冻结路由、共同 INT8 骨干、主体划分、最大每输入预算及风险定义。诊断候选为原 pilot 阈值、原 native CIC 阈值和接受/拒绝全部端点。'
              '接受率目标固定为 10%–90%（10 pp 步长），错误风险目标固定为 1%、2.5%、5%、7.5%、10%；仅在 model-select 上选择诊断门控并在测试前保存哈希。'
              '全部候选的测试结果和描述性三维 MAC Pareto 标记见 `reports/p9/pareto_candidates.csv`；未按测试结果选择或推荐某个阈值。', '',
              '**限制：相同开发期目标不保证相同测试接受率或测试错误率。** 本阶段没有通过测试集分位数、插值或阈值优化强制配平；'
              '以下结果只作 development-target matched 诊断，不能冒称严格相同测试接受率/风险的确认实验，也不替代 native CIC 认证。NULL 原策略保持 NULL。', '',
              '| 数据组 | 80%开发目标：测试接受率 B2/P (%) | 对应测试错误率 B2/P (%) | 10%开发风险目标：测试接受率 B2/P (%) | 对应测试错误率 B2/P (%) |', '|---|---|---|---|---|']
    for g in LABELS:
        cells = [LABELS[g]]
        for criterion, target, metric in [('acceptance', .8, 'acceptance'), ('acceptance', .8, 'risk'), ('risk', .1, 'acceptance'), ('risk', .1, 'risk')]:
            frame = matched[(matched['group'] == g) & (matched['criterion'] == criterion) & np.isclose(matched['target'], target)]
            formatted = []
            for v in ('B2', 'P'):
                values = frame[frame['variant'] == v][metric].tolist()
                value = fmt(avg(values), 100)
                if metric == 'risk':
                    valid = sum(item is not None and np.isfinite(item) for item in values)
                    value += f' (n={valid}/{len(values)})'
                formatted.append(value)
            cells.append('/'.join(formatted))
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '风险均值旁列出非 NULL 种子数，不能把不同有效种子子集的均值直接视为配对优势；接受率均值包含全部五种子。', '',
              '**同计算预算：**两种原策略具有相同最大每输入骨干 MAC 预算，实际平均成本仍不同。表格保留全部实际 MAC；'
              '同时给出每百万 MAC 的正确接受数量，以及乘以同一开发期参考预算的正确接受产出。后者是吞吐量归一化核算，'
              '不是同一批输入上已执行的等平均预算新策略，不应作为“严格相同平均周期实验”结论。改变拒识阈值不会减少已执行路由成本。', '',
              '## 7. 真实 MCU 归档开销', '',
              '以下为同一代表性 Q15 seed-42 策略、4,698 个窗口的五种独立执行模式；与软件五种子均值分开。', '',
              '| 模式 | 接受率 (%) | 接受错误率 (%) | 平均周期 | p95周期 | 平均退出深度 |', '|---|---:|---:|---:|---:|---:|']
    for _, row in device.iterrows():
        lines.append(f'| {row["mode"]} | {row["acceptance"]*100:.2f} | {row["risk"]*100:.2f} | {row["mean_cycles"]:.0f} | {row["p95_cycles"]:.0f} | {row["mean_depth"]:.3f} |')
    lines += ['', '| B2/P停在同一出口的配对 | 样本数 | P−B2完整策略平均周期 |', '|---|---:|---:|']
    for row in device_info['paired_same_exit']:
        lines.append(f'| 出口{row["exit"]} | {row["matched_rows"]} | {fmt(row["mean_policy_cycle_difference"],digits=1)} |')
    lines += ['', '完整的“模式×终止出口”条件周期均值/p95/样本数另存 `reports/p9/device_cycles_by_exit.csv`；这是真实完整策略的条件测量，不是单层组件耗时。'
              'native 五模式的周期-风险-接受率 Pareto 标记见 `device_runtime.csv`。'
              '同出口配对仍包含完整策略、评分、分支和结果构造，不能标作纯 EEFP 组件周期。p95 差异是分布分位数差，不能按均值分解。'
              '固定点固件中的修正路径在中间出口构造完整特征；B2 只在终止时构造终端特征。源码支持存在额外工作，但具体组件成本还需仪器化后上板测量。', '',
              '尚未测量：逐出口纯骨干周期、纯特征/线性头周期、纯 EEFP 增量周期；能耗始终 NOT_MEASURED。当前未检测到调试器或串口设备，未烧录新固件。', '',
              '## 8. 产物、执行与复现', '',
              '要求的三张图及 PDF/PNG 伴随文件：', '',
              '- `figures/P9_Exit_Transition.svg`：相邻出口四类转换，全部种子及均值±SD。',
              '- `figures/P9_Routing_Accuracy.svg`：Oracle准确率空间与同总体可纠正错误排序差。',
              '- `figures/P9_Risk_Coverage_Runtime.svg`：开发目标匹配后的实际测试差异及真实 Q15 运行点。', '',
              '图中未排除任何 canonical 数据组或种子；单类指标以 NULL 保留在源表，图上无定义值不伪绘为零。', '',
              '实际执行命令：', '',
              '```powershell',
              '.venv/Scripts/python.exe -X utf8 -c "from ferc_tinyml.official_eefp import run_official_smoke; import json; print(json.dumps(run_official_smoke(\'third_party/rethinking-calibration-for-eenns-main\', \'data/raw/eefp.zip\'), indent=2))"',
              '.venv/Scripts/python.exe -m pytest tests/test_p9_diagnosis.py -q',
              '.venv/Scripts/python.exe -X utf8 scripts/run_p9_diagnosis.py --group motionsense --seed 42',
              '.venv/Scripts/python.exe -X utf8 scripts/run_p9_diagnosis.py',
              '.venv/Scripts/python.exe -X utf8 scripts/build_p9_report.py --qa-scripts <nature-figure-audit-scripts-directory>',
              '```', '',
              '官方 smoke、GREEN 单元测试、代表性 smoke 和完整 60 组分析退出码均为 0。首次 RED 测试因新增模块不存在退出 1，日志保留；'
              'PDF 初次终端提取遇 GBK 编码错误，改用 `-X utf8` 后成功，未改变源文件。', '',
              f'分析代码冻结 revision：`{manifest["source_revision"]}`；Python {manifest["python"]}、PyTorch {manifest["torch"]}、NumPy {manifest["numpy"]}。'
              '每组 diagnosis.json 保存原始实验 revision、配置、seed、数据/模型清单哈希、阈值冻结哈希及重新提取预测哈希。', '',
              '最终执行日志：`reports/p9_execution_final.log`；来源与输出 SHA256：`reports/p9/manifest.json`、最终交付索引 `reports/p9/delivery_manifest.json`。'
              '正式完成状态以最终验收文件中的测试、图形 QA 及硬件缺口为准。', '',
              '## 9. 后续决策边界', '',
              '继续优化存在诊断依据，但本阶段没有训练或验证任何改进策略。下一阶段若获授权，应只用开发主体研究目标对齐和成本模型，'
              '冻结版本后再在独立未使用主体/会话上确认。当前数据支持“有 Oracle 空间”，不支持承诺未来优化一定改善 B2。', '',
              'P9 尚未完全满足的测量/严格匹配项：新 MCU 组件计时；严格相同测试接受率、错误风险及平均 MCU 周期的独立确认。'
              '上述缺口均明确登记，不能因软件输出和图表齐备而标为已完成。', '',
              '## 10. 额外只读检查发现的既有 P8 索引失配', '',
              '`scripts/run_p8.py --check` 实际退出 1。临时目录重建后的唯一索引差异是 `sources[docs/limitations.md]` 的 SHA256：'
              '原索引记录 `60e0120be4d7ee201a6348bedcf34d110939074155e7f5647302ff73fecb6686`，当前源文件为 '
              '`abe9f205a3c805d42e7f35526b3b7d0bc4e32dd21fe774355d9879ea8743ef5f`。'
              'P9 起始 revision 至今的该源文件和 `papers/result_index.json` 都未变，故这是 P9 前已有的 P8 元数据未同步，'
              '不是 P9 修改了旧论文内容。只读诊断日志 `reports/p9_p8_preexisting_diagnostic.log`，本阶段未改写旧 P8 索引或稿件。'
              'P9 软件核验通过不能表述为整个项目所有阶段校验均通过。']
    (ROOT / 'reports' / 'P9_EEFP_Diagnosis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-scripts', type=Path, required=True, help='Directory containing audit_panel_alignment.py')
    args = parser.parse_args()
    sys.path.insert(0, str(args.qa_scripts.resolve()))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    records = json.loads((TABLES / 'diagnosis.json').read_text(encoding='utf-8'))['runs']
    matched = pd.read_csv(TABLES / 'matched_operating_points.csv')
    device = pd.read_csv(TABLES / 'device_runtime.csv')
    figures(records, matched, device, require_matplotlib_panel_alignment)
    report(records, matched, device)
    payload = {'status': 'GENERATED_AWAITING_RENDERED_QA', 'run_count': len(records),
               'artifacts': {str(p.relative_to(ROOT)): sha256(p) for p in [ROOT/'reports/P9_EEFP_Diagnosis.md',
                   *[FIGURES/f'{name}.{ext}' for name in ['P9_Exit_Transition','P9_Routing_Accuracy','P9_Risk_Coverage_Runtime'] for ext in ['svg','pdf','png']]]}}
    (TABLES / 'report_build.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'BUILT', 'figures': 3, 'report': 'reports/P9_EEFP_Diagnosis.md'}))


if __name__ == '__main__':
    main()
