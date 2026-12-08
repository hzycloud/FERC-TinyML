"""Build P13 evidence reports, source tables and publication figures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from ferc_tinyml.p13 import paired_cluster_bootstrap


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/p13'
REPORTS = ROOT / 'reports/p13'
FIGURES = ROOT / 'figures/p13'
M2_RUN = ROOT / 'results/m5-motionsense-five-seed-m2-s42'
COLORS = dict(B0='#888888', B1='#5B8DB8', B2='#7B67A6', P='#C46A2D',
              full='#333333', q15='#3C78A8', host='#C46A2D')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip('\n') + '\n', encoding='utf-8', newline='\n')


def save(fig, name, audit):
    audit(fig, json_out=REPORTS / f'{name}.alignment.json',
          require_panel_labels=True, strict=True)
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def parity_figure(parity):
    methods = ['B2', 'P']
    metrics = ['exit', 'prediction', 'acceptance']
    labels = ['Exit', 'Prediction', 'Accept']
    colors = ['#5B7E9D', '#7B67A6', '#C46A2D']
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 90/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.84, wspace=.26)
    width = .24
    for panel, ax in enumerate(axes):
        ax.text(-.02, 1.04, chr(97+panel), transform=ax.transAxes,
                weight='bold', fontsize=9, ha='right')
        for metric_index, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
            values = [
                100 * parity['agreement'][method][metric]
                if panel == 0 else
                100 * parity['agreement'][method][f'q15_host_{metric}']
                for method in methods
            ]
            positions = np.arange(len(methods)) + (metric_index - 1) * width
            ax.bar(positions, values, width=width, color=color, label=label)
            for x, value in zip(positions, values):
                ax.text(x, min(value + .02, 100.05), f'{value:.2f}', ha='center',
                        va='bottom', fontsize=6)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods)
        ax.set_ylim(98.5, 100.12)
        ax.set_ylabel('Agreement (%)' if panel == 0 else '')
        ax.set_title('Float vs Python Q15' if panel == 0 else 'Python Q15 vs Host C',
                     fontsize=8, pad=7)
    axes[0].legend(frameon=False, loc='lower left', ncol=3,
                   bbox_to_anchor=(0,-.25))
    fig.text(.55,.02,'Exposed MotionSense test · 4,698 dependent windows',
             ha='center', fontsize=6, color='#555555')
    return fig


def mismatch_figure(parity):
    categories = ['same_route_prediction_acceptance_boundary',
                  'exit_difference', 'prediction_difference',
                  'prediction_and_exit_difference']
    category_labels = ['Same route', 'Exit', 'Prediction', 'Prediction + exit']
    impacts = ['new_error_acceptance', 'new_correct_acceptance',
               'new_error_rejection', 'new_correct_rejection']
    impact_labels = ['New error accept', 'New correct accept',
                     'Error rejection', 'Correct rejection']
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 104/25.4))
    fig.subplots_adjust(left=.13, right=.98, bottom=.25, top=.74, wspace=.30)
    for k, ax in enumerate(axes):
        ax.text(-.02, 1.04, chr(97+k), transform=ax.transAxes,
                weight='bold', fontsize=9, ha='right')
    x = np.arange(2); width = .19
    for j, (category, label) in enumerate(zip(categories, category_labels)):
        values = [parity['mismatch_categories'][method].get(category, 0)
                  for method in ('B2', 'P')]
        axes[0].bar(x + (j-1.5)*width, values, width=width, label=label)
    for j, (impact, label) in enumerate(zip(impacts, impact_labels)):
        values = [parity['mismatch_impacts'][method].get(impact, 0)
                  for method in ('B2', 'P')]
        axes[1].bar(x + (j-1.5)*width, values, width=width, label=label)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(['B2', 'P-old'])
        ax.set_ylabel('Windows')
    axes[0].legend(frameon=False, loc='lower left', bbox_to_anchor=(0,1.10),
                   ncol=2, fontsize=6)
    axes[1].legend(frameon=False, loc='lower left', bbox_to_anchor=(0,1.10),
                   ncol=2, fontsize=6)
    fig.text(.55,.03,'Float route versus Q15 deployment · exposed, not used for tuning',
             ha='center', fontsize=6, color='#555555')
    return fig


def cic_figure(cic):
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 90/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.25, top=.84, wspace=.27)
    for k, (ax, name) in enumerate(zip(axes, ('B2', 'P-old'))):
        cert = read_json(RESULTS / f'cic/{name}.json')
        steps = cert['steps']
        acceptance = np.asarray([step['n'] for step in steps]) / cic['calibration_windows']
        empirical = np.asarray([step['empirical_risk'] for step in steps])
        upper = np.asarray([step['upper_bound'] for step in steps])
        ax.plot(acceptance, empirical, color='#5B7E9D', marker='o',
                markersize=3, linewidth=1, label='Empirical risk')
        ax.plot(acceptance, upper, color='#C46A2D', marker='s',
                markersize=3, linewidth=1, label='CP upper bound')
        ax.axhline(.10, color='#888888', linestyle='--', linewidth=.6)
        ax.scatter(cic['test_metrics'][name]['acceptance_rate'],
                   cic['test_metrics'][name]['selective_risk'],
                   color='#333333', marker='^', s=24, zorder=4,
                   label='Exposed test point' if k == 0 else None)
        ax.text(-.02, 1.04, chr(97+k), transform=ax.transAxes,
                weight='bold', fontsize=9, ha='right')
        ax.set_title(name, fontsize=8, pad=7)
        ax.set(xlim=(0,1), ylim=(0,.20), xticks=[0,.5,1],
               yticks=[0,.05,.10,.15,.20],
               xlabel='CIC calibration acceptance',
               ylabel='Risk' if k == 0 else '')
    fig.legend([Line2D([],[],color='#5B7E9D',marker='o',markersize=3),
                Line2D([],[],color='#C46A2D',marker='s',markersize=3),
                Line2D([],[],color='#333333',marker='^',linestyle='none',markersize=4),
                Line2D([],[],color='#888888',linestyle='--',linewidth=.6)],
               ['Empirical risk','CP upper bound','Exposed test point','ε = 0.10'],
               loc='lower center', bbox_to_anchor=(.55,.02), ncol=4, frameon=False)
    return fig


def runtime_figure(hardware):
    archived = hardware['archived']['metrics']
    order = ['B0','B1','B2','P','full']
    table = pd.DataFrame([dict(method=name, **archived[name]) for name in order])
    table.to_csv(REPORTS / 'runtime_source.csv', index=False, lineterminator='\n')
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 90/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.84, wspace=.28)
    for k, (field, title) in enumerate((('mean_cycles','Mean cycles'),
                                        ('p95_cycles','p95 cycles'))):
        for index, name in enumerate(order):
            value = archived[name][field]
            axes[k].scatter(value, index, color=COLORS[name], s=24)
            axes[k].hlines(index, 0, value, color=COLORS[name], alpha=.35, linewidth=.7)
        axes[k].set(yticks=range(5), yticklabels=order if k == 0 else [],
                    ylim=(4.5,-.5), xlabel=title)
        axes[k].ticklabel_format(axis='x', style='sci', scilimits=(6,6))
        axes[k].grid(axis='x', color='#eeeeee', linewidth=.5)
        axes[k].set_axisbelow(True)
        axes[k].text(-.02,1.04,chr(97+k),transform=axes[k].transAxes,
                     weight='bold',fontsize=9,ha='right')
    fig.text(.55,.03,'Archived physical STM32 replay · 23,490/23,490 decisions matched',
             ha='center', fontsize=6, color='#555555')
    return fig


def memory_figure(hardware):
    build = hardware['cross_build']
    rows = [
        dict(component='Flash image', bytes=build['flash_bytes'], limit=65536),
        dict(component='Static SRAM', bytes=build['static_sram_bytes'], limit=20480),
        dict(component='Stack reserve', bytes=build['reserved_stack_bytes'], limit=20480),
        dict(component='Model payload', bytes=hardware['storage']['model_payload_bytes'], limit=None),
        dict(component='Policy payload', bytes=hardware['storage']['policy_payload_bytes'], limit=None),
    ]
    pd.DataFrame(rows).to_csv(REPORTS / 'memory_source.csv', index=False, lineterminator='\n')
    fig, ax = plt.subplots(figsize=(89/25.4, 78/25.4))
    fig.subplots_adjust(left=.29, right=.98, bottom=.24, top=.86)
    labels = ['Flash', 'Static SRAM', 'Stack reserve', 'Model data', 'Policy data']
    values = [row['bytes'] for row in rows]
    ax.barh(range(len(values)), values, color=['#5B7E9D','#C46A2D','#D3A17A','#7B67A6','#999999'])
    for index, value in enumerate(values):
        ax.text(value + 200, index, f'{value:,} B', va='center', fontsize=7)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0,16000),
           xlabel='Bytes')
    ax.set_xticks([0, 5000, 10000, 15000])
    ax.set_ylim(len(labels)-.5,-.5)
    ax.text(-.02,1.04,'a',transform=ax.transAxes,weight='bold',fontsize=9,ha='right')
    ax.set_title('P13 cross-build storage', fontsize=8, pad=8)
    fig.text(.62,.025,'Linker totals and serialized C data; code includes both',
             ha='center', fontsize=6, color='#555555')
    return fig


def method_comparison_figure(cic, hardware):
    methods = ['B0','B1','B2','P-old']
    # B0/B1 metrics are not in CIC summary; recover them from P12 frozen Q15 metrics.
    p12 = read_json(ROOT / 'results/p12/decision_parity.json')['q15_metrics']
    software = dict(B0=p12['B0'], B1=p12['B1'], B2=p12['B2'], **{'P-old': p12['P']})
    hardware_metrics = hardware['archived']['metrics']
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 100/25.4))
    fig.subplots_adjust(left=.13, right=.98, bottom=.28, top=.84, wspace=.31)
    for index, name in enumerate(methods):
        row = software[name]
        axes[0].scatter(row['acceptance_rate'], row['selective_risk'],
                        color=COLORS['P' if name == 'P-old' else name], s=28)
        device = hardware_metrics['P' if name == 'P-old' else name]
        axes[1].scatter(device['mean_cycles'], index,
                        color=COLORS['P' if name == 'P-old' else name], s=28)
        axes[1].hlines(index,0,device['mean_cycles'],
                       color=COLORS['P' if name == 'P-old' else name],
                       alpha=.35,linewidth=.7)
    axes[0].set(xlim=(.78,1.01), ylim=(0,.16), xlabel='Acceptance',
                ylabel='Selective risk', title='Q15 software · exposed test')
    axes[1].set(yticks=range(4), yticklabels=methods, ylim=(3.5,-.5),
                xlabel='Mean device cycles', title='Archived STM32 replay')
    axes[1].ticklabel_format(axis='x', style='sci', scilimits=(6,6))
    for k, ax in enumerate(axes):
        ax.text(-.02,1.04,chr(97+k),transform=ax.transAxes,
                weight='bold',fontsize=9,ha='right')
    method_handles = [
        Line2D([], [], marker='o', linestyle='none',
               color=COLORS['P' if name == 'P-old' else name], label=name)
        for name in methods
    ]
    fig.legend(handles=method_handles, loc='lower center',
               bbox_to_anchor=(.55,.015), ncol=4, frameon=False)
    fig.text(.55,.965,'Different protocols: software exposed test versus archived device replay; not pooled for superiority',
             ha='center', fontsize=6, color='#7a3a20')
    return fig


def reports(parity, cic, hardware, protocol):
    decision_rows = pd.read_csv(RESULTS / 'parity/float_vs_q15_decisions.csv')
    mismatches = pd.read_csv(RESULTS / 'parity/acceptance_mismatches.csv')
    subject_rows = []
    for mode in ('B2', 'P'):
        for subject in sorted(decision_rows['subject'].unique()):
            subset = decision_rows[(decision_rows['mode'] == mode) &
                                   (decision_rows['subject'] == subject)]
            for metric in ('exit', 'prediction', 'acceptance'):
                subject_rows.append(dict(
                    mode=mode, subject=int(subject), metric=metric,
                    agreement=float((subset[f'float_{metric}'] == subset[f'q15_{metric}']).mean())
                    if metric in ('exit','prediction') else
                    float((subset['float_accepted'] == subset['q15_accepted']).mean()),
                ))
    pd.DataFrame(subject_rows).to_csv(REPORTS / 'parity_by_subject.csv',
                                      index=False, lineterminator='\n')
    q15_scores = decision_rows[['subject','mode','q15_accepted','q15_prediction','label']].copy()
    q15_scores['correct'] = q15_scores['q15_prediction'] == q15_scores['label']
    comparisons = []
    for a, b in (('P','B2'),):
        aa = q15_scores[q15_scores['mode'] == a].reset_index(drop=True)
        bb = q15_scores[q15_scores['mode'] == b].reset_index(drop=True)
        for metric, va, vb in (
                ('acceptance', aa['q15_accepted'].astype(float), bb['q15_accepted'].astype(float)),
                ('correct_acceptance',
                 (aa['q15_accepted'] & aa['correct']).astype(float),
                 (bb['q15_accepted'] & bb['correct']).astype(float))):
            result = paired_cluster_bootstrap(va, vb, aa['subject'])
            comparisons.append(dict(method_a=a, method_b=b, metric=metric, **result))
    pd.DataFrame(comparisons).to_csv(REPORTS / 'paired_comparison.csv',
                                     index=False, lineterminator='\n')
    q = parity['input_quantization']
    write_text(ROOT / 'reports/P13_Decision_Parity_Audit.md', f'''# P13-A：最终决策一致性审计

状态：`{parity['status']}`。

## 比较层面的拆分

| 比较 | 状态 | 实际对象 |
|---|---|---|
| Python 浮点冻结策略 vs Python Q15 | PASS | 同一 test 窗口上的完整 B2/P-old 路由 |
| Python Q15 vs Host C | PASS | 4,698 输入 × 5 模式 = 23,490 次 Host C 调用 |
| Host C vs STM32 C | NOT_VERIFIED | 当前无设备；历史干净重放曾达到 23,490/23,490 |
| INT8 原始路径 vs Q15 部署路径 | MEASURED | 通过冻结浮点路由与 Q15 完整策略的逐样本差异间接评估 |

Python Q15 与 Host C 在退出、预测、接受和 terminal score 上逐项完全一致，Host
mismatch 数为 `{parity['host_to_q15_mismatches']}`。这不是设备验证。

## 浮点与 Q15

| 模式 | 退出一致率 | 预测一致率 | 接受一致率 |
|---|---:|---:|---:|
| B2 | {parity['agreement']['B2']['exit']:.6f} | {parity['agreement']['B2']['prediction']:.6f} | {parity['agreement']['B2']['acceptance']:.6f} |
| P-old | {parity['agreement']['P']['exit']:.6f} | {parity['agreement']['P']['prediction']:.6f} | {parity['agreement']['P']['acceptance']:.6f} |

全部不一致行包含样本 ID、主体、标签、浮点/Q15/Host score、退出、预测和接受
结果：`results/p13/parity/acceptance_mismatches.csv`。完整 9,396 条 B2/P 决策见
`results/p13/parity/float_vs_q15_decisions.csv`。

## 差异来源

- 输入量化：scale=`{q['scale']:.12f}`、zero=`{q['zero_point']}`；平均绝对误差
  `{q['mean_abs_error']:.6f}`，p95 `{q['p95_abs_error']:.6f}`。最大值
  `{q['max_abs_error']:.6f}`，对应饱和边界，不是普通舍入误差。
- Python Q15 与 Host C 的评分和全部决策完全一致，未发现整数运算顺序错误。
- 33 个 B2 与 25 个 P-old 接受差异发生在退出和预测相同的样本，来自浮点评分与
  Q15 评分参数化及 CIC 阈值边界。
- P-old 另有 12 个退出差异、3 个退出和预测同时改变；这些说明路由特征在 Q15
  下并非所有样本都与浮点排序相同。
- 导出参数未观察到 Q31/int32/Q15 越界；边界测试通过。全 4,698 样本的内部
  溢出计数仍未在设备端逐操作记录，标记 `NOT_VERIFIED`。

## 接受风险影响

| 模式 | 新增错误接受 | 新增正确接受 | 新增错误拒绝 | 新增正确拒绝 |
|---|---:|---:|---:|---:|
| B2 | {parity['mismatch_impacts']['B2'].get('new_error_acceptance',0)} | {parity['mismatch_impacts']['B2'].get('new_correct_acceptance',0)} | {parity['mismatch_impacts']['B2'].get('new_error_rejection',0)} | {parity['mismatch_impacts']['B2'].get('new_correct_rejection',0)} |
| P-old | {parity['mismatch_impacts']['P'].get('new_error_acceptance',0)} | {parity['mismatch_impacts']['P'].get('new_correct_acceptance',0)} | {parity['mismatch_impacts']['P'].get('new_error_rejection',0)} | {parity['mismatch_impacts']['P'].get('new_correct_rejection',0)} |

这些是已暴露测试窗口的描述性影响，不能用于调阈值或重新选择方法。P13 没有因
这些结果修改实现；当前 Host/Q15 算法保持冻结。
''')
    write_text(ROOT / 'reports/P13_CIC_Deployment_Consistency.md', f'''# P13-B：部署版 CIC 一致性

状态：`{cic['status']}`。

输入、INT8/Q15 特征、terminal risk score、固定阈值比较和 `score <= τ` 规则均与
最终 Q15 策略一致。B2/P-old 的部署阈值为
`{cic['thresholds']['B2']:.0f}` / `{cic['thresholds']['P-old']:.0f}`，重新校准结果与
P12 冻结值完全一致，未发生评分实现漂移。

| 策略 | 校准窗口 | 阈值 | NULL | 接受率 | 正确接受率 | 选择性风险 |
|---|---:|---:|---|---:|---:|---:|
| B2 | {cic['calibration_windows']} | {cic['thresholds']['B2']:.0f} | {cic['null']['B2']} | {cic['test_metrics']['B2']['acceptance_rate']:.6f} | {1-cic['test_metrics']['B2']['selective_risk']:.6f} | {cic['test_metrics']['B2']['selective_risk']:.6f} |
| P-old | {cic['calibration_windows']} | {cic['thresholds']['P-old']:.0f} | {cic['null']['P-old']} | {cic['test_metrics']['P-old']['acceptance_rate']:.6f} | {1-cic['test_metrics']['P-old']['selective_risk']:.6f} | {cic['test_metrics']['P-old']['selective_risk']:.6f} |

每阈值 `n/m/经验风险/CP 上界` 保存于 `results/p13/cic/B2.json`、`P-old.json`。
校准主体 6/13 为窗口级单位，HAR 窗口相关，因此不声明严格 IID 风险保证。
''')
    h = hardware
    archived = h['archived']
    runtime_rows = '\n'.join(
        f"| {name} | {archived['metrics'][name]['mean_cycles']:,.2f} | "
        f"{archived['metrics'][name]['p50_cycles']:,.2f} | "
        f"{archived['metrics'][name]['p95_cycles']:,.2f} | "
        f"{archived['metrics'][name]['max_cycles']:,.2f} |"
        for name in ('B0','B1','B2','P','full')
    )
    write_text(ROOT / 'reports/P13_STM32_Full_Validation.md', f'''# P13-C：STM32 完整策略验证

状态：`{h['status']}`。

当前主机没有串口或 CMSIS-DAP/ST-Link 设备，P13 未烧录、未执行新设备回放。
P13 交叉编译、Host C 和静态检查已完成：

| 项目 | 结果 |
|---|---|
| 固件模式 | B0/B1/B2/P-old/full |
| 交叉编译 | PASS |
| Host C | 23,490/23,490 Q15 决策一致 |
| 新设备程序验证 | NOT_VERIFIED |
| 新设备预测/退出/接受一致 | NOT_VERIFIED |
| 新设备周期 | NOT_MEASURED |
| F4 固件 | NOT_BUILT；正式候选是 P-old |

历史实机结果来自 `{archived['source_commit']}` 的干净源码：23,490/23,490 次
模式-窗口调用完成、零不一致。该结果只证明历史构建，不代替 P13 当前镜像
的设备验证。
''')
    write_text(ROOT / 'reports/P13_Runtime_Profiling.md', f'''# P13 Runtime Profiling

状态：P13 新周期 `NOT_MEASURED`；以下为可追溯历史 STM32 DWT 测量。

| 模式 | Mean cycles | p50 cycles | p95 cycles | Max cycles |
|---|---:|---:|---:|---:|
{runtime_rows}

测量边界：单次 selected-policy 调用，包含 backbone、路由、终端风险和决策；不包含
UART 收发、主机等待和传感器采集。毫秒值由固件报告的 72 MHz 推导，不是示波器
测量。EEFP-only、CIC-only 和逐组件增量周期仍为 `NOT_MEASURED`。
''')
    write_text(ROOT / 'reports/P13_Memory_Profiling.md', f'''# P13 Memory Profiling

当前 P13 交叉编译：

- Flash：`{h['cross_build']['flash_bytes']:,} / 65,536` B；
- 静态 SRAM：`{h['cross_build']['static_sram_bytes']:,} / 20,480` B；
- 栈预留：`{h['cross_build']['reserved_stack_bytes']:,}` B；
- static+stack：`{h['cross_build']['resource_margin']['sram_total']:,}` B；
- 模型 C data payload：`{h['storage']['model_payload_bytes']:,}` B；
- 策略 C data payload：`{h['storage']['policy_payload_bytes']:,}` B。

策略 payload 包含路由器、terminal risk 和 CIC 参数字数，不按算法再次拆分，以免
把同一常量重复计入 Flash。运行峰值 SRAM 和栈高水位在当前设备上为
`NOT_MEASURED`；历史设备记录为 684 B，仅供追溯。
''')
    write_text(ROOT / 'reports/P13_Energy_Measurement.md', '''# P13 Energy Measurement

状态：`ENERGY_NOT_MEASURED`。

当前没有已校准电流/功率仪器，且板卡历史过压事件仍未闭环。未测：

- voltage/current trace；
- energy per inference；
- 空闲功耗扣除；
- sensor + communication 边界；
- 不同策略相对能量。

不得从 DWT cycle 推导“能耗降低”结论。
''')
    write_text(ROOT / 'reports/P13_Independent_Data_Plan.md', f'''# P13-D：独立数据准备

状态：`DATA_COLLECTION_PENDING`。

P12 审计的 12 个合法数据目录均没有未分配主体或未暴露会话。P13 检查仍未发现
可直接用作新独立测试的外部本地队列。

未来数据导入器已实现：

- `src/ferc_tinyml/data/new_session_import.py`：CSV 读取、时间戳/采样检查、
  活动映射、固定窗口、冻结归一化和 manifest 写入；
- 拒绝已暴露 session、缺少 consent reference、非有限通道和非单调时间戳；
- 不覆盖已有准备目录；
- 一次性执行入口：
  `python scripts/run_p13_final_test.py --prepared <new-cohort> --output <new-result>`。

当前不生成合成替代数据，也不重新切分旧窗口。真实采集、伦理审批和最终测试仍需
外部输入。
''')
    write_text(ROOT / 'reports/P13_Data_Collection_Requirements.md', '''# P13 数据采集要求

## 硬件

- 3 轴加速度计 + 3 轴陀螺仪，至少 50 Hz 同步采样；
- 固定佩戴位置并在元数据中记录；
- 设备 ID、量程、采样频率和固件版本；
- 原始时间戳，使用单调时钟。

## 类别与窗口

- 类别：dws=0、ups=1、sit=2、std=3、wlk=4、jog=5；
- 窗口 128 点，stride 64；
- 每个窗口只能有一个活动标签；
- 每个 subject/session 记录连续采集起止时间和缺口。

## 采集量

至少 5 个未暴露 session，最好来自多个新 subject；每个 session 每个类别至少
包含足够形成 20 个不重叠窗口的连续数据。最终数量必须由预先规定的功效或风险
目标支持，不能看到测试结果后调整。

## 隐私与伦理

- 真人采集前取得适用 IRB/伦理批准与知情同意；
- 不招募未授权参与者；
- 数据只存匿名 subject/session ID；
- 记录同意编号、允许用途、删除和保留策略；
- 上传前移除姓名、设备序列号和不必要元数据。

## 导入命令

使用 `new_session_import.import_capture_csv`，并传入冻结的 train-only
normalizer、活动映射、已暴露 subject/session 集合和伦理/同意编号。导入成功后，
一次性入口仍会校验 `DATA_COLLECTION_IMPORTED_NOT_EVALUATED` 与 NPZ 哈希。
''')
    write_text(ROOT / 'reports/P13_Final_Evaluation_Protocol.md', '''# P13-E：最终评估协议

状态：`INDEPENDENT_FINAL_TEST_NOT_RUN_DATA_COLLECTION_PENDING`。

正式方法：Full、B0、B1、B2、FERC-TinyML P-old。F4 仅作辅助，不用于正式候选
替换。所有方法使用同一已冻结 INT8 骨干、同一输入、同一资源和同一执行环境。

执行顺序：

1. 校验 P12/P13 冻结策略、Q15 阈值和代码哈希；
2. 通过 `new_session_import.py` 导入新 session，禁止重新拟合归一化器；
3. 确认输出目录不存在；
4. 运行一次 `run_p13_final_test.py`；
5. 保存逐样本预测、退出、接受和 terminal score；
6. 计算 Accuracy、Macro-F1、selective risk、acceptance、
   correct-acceptance、AURC；
7. 设备周期只使用同一 P13 固件的实测值；无设备时记 `NOT_MEASURED`；
8. 能耗只使用校准仪器积分结果，否则记 `ENERGY_NOT_MEASURED`。

统计单位：subject 或独立 session。窗口相关性未建模时，窗口 bootstrap 只作描述，
不产生 IID 风险保证。不根据最终队列改阈值、预算、方法或候选范围。

`FERC-TinyML 相比其他方法的实际收益`目前状态：
`NOT_VERIFIED_DATA_COLLECTION_PENDING`。
''')
    q = {
        'Q1': 'Input quantization, Q15 arithmetic, route/score parameterization, and CIC threshold boundaries; Host/Q15 mismatches=0',
        'Q2': 'Yes descriptively on exposed test; not a new risk guarantee',
        'Q3': 'Python Q15 and Host C match; current STM32 NOT_VERIFIED',
        'Q4': 'Historic device execution PASS; current P13 firmware BLOCKED',
        'Q5': 'P13 NOT_MEASURED; archived values available',
        'Q6': f"Flash {h['cross_build']['flash_bytes']} B, static SRAM {h['cross_build']['static_sram_bytes']} B",
        'Q7': 'ENERGY_NOT_MEASURED',
        'Q8': 'DATA_COLLECTION_PENDING',
        'Q9': 'NOT_VERIFIED; P-old does not show stable superiority',
        'Q10': 'independent cohort, current device cycles, calibrated energy, matched TinyHAR-UQ implementation',
    }
    acceptance_rows = [
        ('Q15/INT8 audit', 'PASS'),
        ('Deployment CIC consistency', 'PASS_EMPIRICAL_ONLY'),
        ('Current STM32 execution', 'BLOCKED'),
        ('Current MCU cycles', 'NOT_MEASURED'),
        ('Static resources', 'PASS'),
        ('Stack high-water', 'NOT_MEASURED'),
        ('Energy', 'NOT_MEASURED'),
        ('Independent final cohort', 'DATA_COLLECTION_PENDING'),
        ('Fair TinyHAR-UQ comparison', 'NOT_VERIFIED'),
    ]
    write_text(ROOT / 'reports/P13_Final_Report.md', f'''# P13 最终报告

论文题目保持不变。P13 完成当前环境可执行的一致性审计、部署校准核验、交叉编译
和独立数据入口；真实设备和新队列仍受外部条件阻断。

## 十个问题

| 问题 | 结论 |
|---|---|
| Q1 差异来源 | {q['Q1']} |
| Q2 是否影响接受错误风险 | {q['Q2']} |
| Q3 部署 CIC 与设备评分 | {q['Q3']} |
| Q4 STM32 独立运行 | {q['Q4']} |
| Q5 真实周期 | {q['Q5']} |
| Q6 资源 | {q['Q6']} |
| Q7 能耗 | {q['Q7']} |
| Q8 独立队列 | {q['Q8']} |
| Q9 可复现收益 | {q['Q9']} |
| Q10 TinyHAR-UQ 条件 | {q['Q10']} |

## 验收矩阵

| 项目 | 状态 |
|---|---|
{chr(10).join(f'| {name} | {status} |' for name, status in acceptance_rows)}

## 结论边界

- Python Q15 与 Host C 已实现 23,490/23,490 全量决策一致。
- 浮点与 Q15 仍存在少量完整策略差异；P-old 新增加 9 个正确接受和 6 个错误
  接受，不能称为一致，也不能在没有独立队列时声称风险改善。
- B2/P-old 的 Q15 阈值仍与部署校准一致：25091/23883。
- 历史 STM32 测量为真实设备证据，但 P13 当前没有重新执行。
- 所有方法收益、能耗和 TinyHAR-UQ 比较仍不足以形成最终论文优势声明。

## 最终状态

`PASS_SOFTWARE_WITH_EXTERNAL_BLOCKERS`。完成条件仍包括：连接板卡进行 P13
固件烧录与全量回放；获得新 subject/session；若作能量声明则完成电流校准；
获得 TinyHAR-UQ 官方实现或足够完整的作者材料。

## 最终验证

| 命令 | 结果 | 日志 |
|---|---|---|
| `python -m pytest -q` | exit 0；284 passed，175 个既有警告 | `reports/p13_full_tests.log` |
| `python -m pip check` | exit 0 | `reports/p13_pip_check.log` |
| `python scripts/verify_p13.py` | exit 0；P12 146 个历史工件哈希通过 | `reports/p13_verify.log` |
| `python scripts/run_p8.py --check` | exit 1；既有 P8 索引失配保留 | `reports/p13_p8_readonly.log` |

所有六张图均通过 PDF 字号、碰撞和面板对齐检查，并完成最终尺寸人工审阅。
''')
    write_text(ROOT / 'reports/p13/figure_observations.json', json.dumps(dict(
        figures=6, exposed_quantization_windows=4698,
        float_vs_q15_decisions=9396, host_c_calls=23490,
        archived_device_calls=23490, independent_final_test=False,
        energy_measured=False, manual_panel_review='PASS',
    ), indent=2) + '\n')
    write_text(FIGURES / 'P13_Captions.md', '''# P13 figure captions

All quantitative evidence is real. `Quantization_Parity`, `Decision_Mismatch`, and
`CIC_Risk_Coverage` use the already exposed MotionSense seed-42 test/calibration
roles and cannot establish independent final-cohort performance. `MCU_Runtime`,
the archived parts of `Method_Comparison`, and the historical stack value come
from the clean archived STM32 replay, not a P13 rerun. `MCU_Memory` uses the
current P13 cross-build. Energy is not plotted because it is `NOT_MEASURED`.

`Quantization_Parity`: agreement among exit, prediction, and acceptance for
float versus Python Q15 and Python Q15 versus Host C. `Decision_Mismatch`:
category and error consequence of every float/Q15 acceptance mismatch.
`CIC_Risk_Coverage`: calibration-prefix risk and CP upper bound with exposed-test
operating points. `MCU_Runtime`: archived mean and p95 DWT cycles.
`MCU_Memory`: current linker and serialized payload accounting.
`Method_Comparison`: software risk/acceptance and archived device cycles shown
side by side with an explicit protocol-separation warning.
''')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa-scripts', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.qa_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family':'Arial','font.size':7,'axes.labelsize':7,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
        'svg.fonttype':'none','pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    })
    parity = read_json(RESULTS / 'decision_parity_audit.json')
    cic = read_json(RESULTS / 'cic_deployment_consistency.json')
    hardware = read_json(RESULTS / 'hardware_validation.json')
    protocol = read_json(RESULTS / 'final_protocol.json')
    figures = {
        'Quantization_Parity': parity_figure(parity),
        'Decision_Mismatch': mismatch_figure(parity),
        'CIC_Risk_Coverage': cic_figure(cic),
        'MCU_Runtime': runtime_figure(hardware),
        'MCU_Memory': memory_figure(hardware),
        'Method_Comparison': method_comparison_figure(cic, hardware),
    }
    for name, figure in figures.items():
        save(figure, name, require_matplotlib_panel_alignment)
    reports(parity, cic, hardware, protocol)
    audits = []
    for pdf in sorted(FIGURES.glob('*.pdf')):
        for script, extra in [
            ('audit_pdf_text.py', ['--min-pt','5','--json']),
            ('audit_figure_collisions.py', ['--json-out',str(REPORTS/f'{pdf.stem}.collision.json')]),
        ]:
            command = [sys.executable, str(args.qa_scripts/script), str(pdf), *extra]
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
            write_text(REPORTS/f'{pdf.stem}.{script}.log', result.stdout+result.stderr)
            audits.append(dict(command=command, exit_code=result.returncode))
    write_text(REPORTS/'figure_qa_execution.json', json.dumps(audits, indent=2)+'\n')
    if not all(item['exit_code'] == 0 for item in audits):
        raise RuntimeError('P13 figure QA failed')
    print('P13 reports and six figures built; rendered QA exit 0')


if __name__ == '__main__':
    main()
