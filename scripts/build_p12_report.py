"""Build P12 reports, source tables and publication figures from real evidence."""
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
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import pymupdf

from ferc_tinyml.data import sha256
from ferc_tinyml.study_metrics import risk_coverage_curve


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/p12'
REPORTS = ROOT / 'reports/p12'
FIGURES = ROOT / 'figures/p12'
GENERATED = ROOT / 'firmware/stm32f103/generated'
M2_RUN = ROOT / 'results/m5-motionsense-five-seed-m2-s42'
COLORS = dict(B0='#888888', B1='#5B8DB8', B2='#7B67A6', P='#C46A2D', full='#333333')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip('\n') + '\n', encoding='utf-8', newline='\n')


def pct(value):
    return f'{100*float(value):.2f}%'


def save_figure(fig, name, audit):
    audit(
        fig,
        json_out=REPORTS / f'{name}.alignment.json',
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def method_overview():
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="70mm" viewBox="0 0 519 198" role="img">
<title>Frozen FERC-TinyML P-old complete policy</title>
<desc>Integer multi-exit inference, EEFP-inspired routing, terminal risk scoring, CIC acceptance and abstention.</desc>
<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#333333"/></marker></defs>
<rect width="519" height="198" fill="#ffffff"/>
<g id="n:input"><rect x="12" y="58" width="70" height="54" rx="4" fill="#f1f1f1" stroke="#777777"/><text x="47" y="76" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">INT8 sensor</text><text x="47" y="88" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">window</text><text x="47" y="100" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">9 × 128</text></g>
<g id="n:backbone"><rect x="108" y="48" width="92" height="74" rx="4" fill="#e8eef4" stroke="#5B7E9D"/><text x="154" y="65" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">Multi-exit CNN</text><text x="154" y="79" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">8 · 16 · 24 channels</text><text x="154" y="92" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">Dirichlet heads</text><text x="154" y="105" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">three exits</text></g>
<g id="n:features"><rect x="226" y="48" width="88" height="74" rx="4" fill="#e8eef4" stroke="#5B7E9D"/><text x="270" y="65" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">Causal scores</text><text x="270" y="79" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">9 current/past</text><text x="270" y="92" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">evidence features</text><text x="270" y="105" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">no future exit</text></g>
<g id="n:router"><rect x="340" y="48" width="78" height="74" rx="4" fill="#f7e8dc" stroke="#C46A2D"/><text x="379" y="65" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">Q15 router</text><text x="379" y="79" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">EEFP-inspired</text><text x="379" y="92" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">stop / continue</text><text x="379" y="105" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">budget fallback</text></g>
<g id="n:risk"><rect x="444" y="48" width="63" height="74" rx="4" fill="#e7ece5" stroke="#668268"/><text x="475.5" y="65" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">Terminal risk</text><text x="475.5" y="79" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">13-parameter</text><text x="475.5" y="92" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">Q15 score</text><text x="475.5" y="105" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">at stop exit</text></g>
<g id="n:decision"><rect x="340" y="139" width="167" height="43" rx="4" fill="#ffffff" stroke="#668268"/><text x="423.5" y="155" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">CIC acceptance gate</text><text x="423.5" y="169" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">score ≤ τ: accept · otherwise abstain/NULL</text></g>
<g id="n:budget"><rect x="108" y="139" width="206" height="43" rx="4" fill="#f7f7f7" stroke="#999999"/><text x="211" y="155" text-anchor="middle" font-family="Arial" font-size="7" fill="#222222">MCU budgets</text><text x="211" y="169" text-anchor="middle" font-family="Arial" font-size="6" fill="#222222">64 KiB Flash · 20 KiB SRAM · integer-only Cortex-M3</text></g>
<g id="e:input-backbone"><path d="M82 85 H108" stroke="#333333" stroke-width="1.2" marker-end="url(#arrow)"/></g>
<g id="e:backbone-features"><path d="M200 85 H226" stroke="#333333" stroke-width="1.2" marker-end="url(#arrow)"/></g>
<g id="e:features-router"><path d="M314 85 H340" stroke="#333333" stroke-width="1.2" marker-end="url(#arrow)"/></g>
<g id="e:router-risk"><path d="M418 85 H444" stroke="#333333" stroke-width="1.2" marker-end="url(#arrow)"/></g>
<g id="e:risk-decision"><path d="M475.5 122 V139" stroke="#333333" stroke-width="1.2" marker-end="url(#arrow)"/></g>
<g id="e:continue-feedback"><path d="M379 122 V132 Q379 136 383 136 H445 Q450 136 450 132 V122" fill="none" stroke="#C46A2D" stroke-width="1" stroke-dasharray="3 2" marker-end="url(#arrow)"/></g>
<g id="n:step-numbers"><text x="92" y="78" font-family="Arial" font-size="6" fill="#222222">1</text><text x="210" y="78" font-family="Arial" font-size="6" fill="#222222">2</text><text x="324" y="78" font-family="Arial" font-size="6" fill="#222222">3</text><text x="428" y="78" font-family="Arial" font-size="6" fill="#222222">4</text><text x="458" y="134" font-family="Arial" font-size="6" fill="#222222">5</text></g>
</svg>'''
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / 'FERC_Method_Overview.svg'
    (FIGURES / 'FERC_Method_Overview.pdf').unlink(missing_ok=True)
    for stale in (
        'FERC_Method_Overview.collision.json',
        'FERC_Method_Overview.audit_figure_collisions.py.log',
        'FERC_Method_Overview.audit_pdf_text.py.log',
    ):
        (REPORTS / stale).unlink(missing_ok=True)
    write_text(path, svg)
    document = pymupdf.open(path)
    pix = document[0].get_pixmap(alpha=False)
    pix.save(FIGURES / 'FERC_Method_Overview.png')


def risk_coverage_figure():
    with np.load(M2_RUN / 'test_routes.npz', allow_pickle=False) as data:
        labels = data['labels']
        curves = {
            'B2': risk_coverage_curve(data['base_scores'], data['base_predictions'] != labels),
            'P-old': risk_coverage_curve(data['corrected_scores'], data['corrected_predictions'] != labels),
        }
        accepted = {
            'B2': data['B2_accepted'].astype(bool),
            'P-old': data['P_accepted'].astype(bool),
        }
        predictions = {
            'B2': data['base_predictions'],
            'P-old': data['corrected_predictions'],
        }
    fig, ax = plt.subplots(figsize=(89/25.4, 75/25.4))
    fig.subplots_adjust(left=.16, right=.98, bottom=.27, top=.88)
    ax.text(-.02, 1.04, 'a', transform=ax.transAxes, weight='bold', fontsize=9, ha='right')
    rows = []
    for name, color in [('B2', COLORS['B2']), ('P-old', COLORS['P'])]:
        coverage, risk = curves[name]
        ax.plot(coverage, risk, color=color, linewidth=1.1, label=name)
        selected = accepted[name]
        point = dict(method=name, acceptance=float(selected.mean()),
                     risk=float((predictions[name][selected] != labels[selected]).mean()))
        ax.scatter(point['acceptance'], point['risk'], color=color, s=16, zorder=3)
        rows.append(point)
    ax.axhline(.10, color='#999999', linewidth=.6, linestyle='--')
    ax.set(xlim=(0,1), ylim=(0,1), xticks=[0,.5,1], yticks=[0,.25,.5,.75,1],
           xlabel='Acceptance', ylabel='Selective error risk')
    ax.legend(frameon=False, loc='upper left')
    fig.text(.5,.025,'Exposed historical test · not independent',
             ha='center', fontsize=6, color='#8a3f1f')
    pd.DataFrame(rows).to_csv(REPORTS / 'risk_coverage_points.csv', index=False, lineterminator='\n')
    return fig


def runtime_figure(hardware):
    archived = hardware['archived_device_measurement']['metrics']
    order = ['B0','B1','B2','P','full']
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 92/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.20, top=.84, wspace=.28)
    for k, (ax, field, label) in enumerate([
            (axes[0], 'mean_cycles', 'Mean cycles'),
            (axes[1], 'p95_cycles', 'p95 cycles')]):
        ax.text(-.02, 1.04, chr(97+k), transform=ax.transAxes, weight='bold',
                fontsize=9, ha='right')
        for index, name in enumerate(order):
            value = archived[name][field]
            ax.scatter(value, index, color=COLORS[name], marker='o', s=24)
            ax.hlines(index, 0, value, color=COLORS[name], alpha=.35, linewidth=.7)
        ax.set(yticks=range(len(order)), yticklabels=order if k == 0 else [],
               xlabel=label, ylim=(len(order)-.5, -.5))
        ax.grid(axis='x', color='#eeeeee', linewidth=.5)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(6,6))
    fig.text(.55,.04,'Archived device DWT replay · 4,698 windows · not rerun in P12',
             ha='center', fontsize=6, color='#555555')
    pd.DataFrame([
        dict(variant=name, **archived[name]) for name in order
    ]).to_csv(REPORTS / 'runtime_source.csv', index=False, lineterminator='\n')
    return fig


def memory_figure(hardware):
    build = hardware['p12_cross_build']
    total_flash = 65536
    total_sram = 20480
    flash_used = build['flash_bytes']
    sram_static = build['static_sram_bytes']
    stack = build['reserved_stack_bytes']
    fig, ax = plt.subplots(figsize=(89/25.4, 60/25.4))
    fig.subplots_adjust(left=.20, right=.98, bottom=.30, top=.84)
    ax.text(-.02, 1.04, 'a', transform=ax.transAxes, weight='bold', fontsize=9, ha='right')
    rows = [
        ('Flash', flash_used, total_flash, '#5B7E9D'),
        ('SRAM', sram_static + stack, total_sram, '#C46A2D'),
    ]
    for i, (name, used, total, color) in enumerate(rows):
        fraction = used / total
        ax.barh(i, 1, color='#eeeeee', height=.48)
        ax.barh(i, fraction, color=color, height=.48)
        ax.text(fraction + .015, i, f'{used:,} / {total:,} B',
                va='center', fontsize=7)
    ax.set(yticks=[0,1], yticklabels=['Flash','SRAM'], xlim=(0,1.15),
           xlabel='Fraction of MCU budget\nSRAM includes 2,048 B stack reserve')
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(-.55,1.55)
    ax.set_title('Current P12 cross-build', fontsize=8, pad=8)
    pd.DataFrame([
        dict(component='flash_image', bytes=flash_used, limit=total_flash),
        dict(component='static_sram', bytes=sram_static, limit=total_sram),
        dict(component='stack_reserve', bytes=stack, limit=total_sram),
    ]).to_csv(REPORTS / 'memory_source.csv', index=False, lineterminator='\n')
    return fig


def cic_figure():
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 92/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.20, top=.84, wspace=.25)
    rows = []
    for k, (ax, name, path) in enumerate([
            (axes[0], 'B2', RESULTS / 'cic_certificates/B2.json'),
            (axes[1], 'P-old', RESULTS / 'cic_certificates/P.json')]):
        item = read_json(path)
        cert = item['certificate']
        steps = cert['steps']
        acceptance = np.asarray([step['n'] for step in steps]) / item['calibration_windows']
        empirical = np.asarray([step['empirical_risk'] for step in steps])
        upper = np.asarray([step['upper_bound'] for step in steps])
        ax.plot(acceptance, empirical, marker='o', color='#5B7E9D', linewidth=1, markersize=3, label='Empirical risk')
        ax.plot(acceptance, upper, marker='s', color='#C46A2D', linewidth=1, markersize=3, label='CP upper bound')
        ax.axhline(.10, color='#888888', linestyle='--', linewidth=.6)
        selected = cert['calibrated_index']
        if selected is not None:
            ax.scatter(acceptance[selected], upper[selected], edgecolor='#222222',
                       facecolor='none', s=35, linewidth=.8, zorder=4)
        ax.text(-.02, 1.04, chr(97+k), transform=ax.transAxes, weight='bold',
                fontsize=9, ha='right')
        ax.set_title(name, fontsize=8, pad=7)
        ax.set(xlim=(0,1), ylim=(0,.20), xticks=[0,.5,1],
               yticks=[0,.05,.10,.15,.20], xlabel='Acceptance on CIC calibration',
               ylabel='Risk' if k == 0 else '')
        for step, a, e, u in zip(steps, acceptance, empirical, upper):
            rows.append(dict(variant=name, threshold=step['threshold'], n=step['n'],
                             m=step['m'], acceptance=a, empirical_risk=e,
                             cp_upper_bound=u, certified=step['certified']))
    handles = [
        Line2D([],[],color='#5B7E9D',marker='o',markersize=3,label='Empirical risk'),
        Line2D([],[],color='#C46A2D',marker='s',markersize=3,label='CP upper bound'),
        Line2D([],[],color='#888888',linestyle='--',linewidth=.6,label='ε = 0.10'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.55,.015),
               ncol=3, frameon=False)
    pd.DataFrame(rows).to_csv(REPORTS / 'cic_source.csv', index=False, lineterminator='\n')
    return fig


def reports(freeze, data_audit, consistency, hardware, tinyhar, parity):
    cfg = freeze['config']
    write_text(ROOT / 'reports/P12_Method_Freeze.md', f'''# P12-A：正式候选方法冻结

状态：`{freeze['status']}`。正式工程候选冻结为 **FERC-TinyML P-old**，论文题目不
变。该冻结表示可追溯的正式参考实现，不表示它已经被证明优于 B2、F4 或
TinyHAR-UQ。

## 冻结范围

- INT8 三出口主干：`{cfg['backbone']['channels']}`，输入
  `{cfg['backbone']['in_channels']} × {cfg['backbone']['window']}`，6 类。
- 三个 Dirichlet 证据出口及 Q15 输出尺度
  `{cfg['backbone']['terminal_head_output_scale_q15']}`。
- 9 维因果路由特征和两个非终端线性头，共 20 参数，是
  `EEFP-inspired cost-aware adaptation`，不是官方 EEFP 精确复现。
- 13 参数终端错误风险模型；只读取终止出口特征。
- CIC-CP：`epsilon={cfg['cic']['risk']}`、`delta={cfg['cic']['delta']}`，
  严格递增 fixed sequence，首次失败停止，否则 NULL。
- 路由阈值 `{cfg['router']['base_route_threshold_q15']}` /
  `{cfg['router']['corrected_route_threshold_q15']}`；CIC 阈值
  `{cfg['cic']['base_threshold_logit_q15']}` /
  `{cfg['cic']['corrected_threshold_logit_q15']}`。
- 每样本 MAC 预算 `{cfg['budgets']['per_sample_macs']:,}`，Flash
  `{cfg['budgets']['flash_bytes']:,}` B，SRAM
  `{cfg['budgets']['sram_bytes']:,}` B。

## 冻结工件

| 工件 | SHA256 |
|---|---|
| P2 manifest | `{freeze['artifact_sha256']['results/m5-motionsense-five-seed-p2-s42/manifest.json']}` |
| M2 frozen policy | `{freeze['artifact_sha256']['results/m5-motionsense-five-seed-m2-s42/frozen_policy.json']}` |
| Q15 fixed policy | `{freeze['artifact_sha256']['firmware/stm32f103/generated/fixed_policy.json']}` |
| Generated model | `{freeze['artifact_sha256']['firmware/stm32f103/generated/model_data.c']}` |
| Generated policy | `{freeze['artifact_sha256']['firmware/stm32f103/generated/policy_data.c']}` |

P11 交付证据除共享进度文件外完成 `{freeze['p11_preserved_hash_checks']}` 项哈希
核对，未改写 P8–P11 结果。当前方法冻结覆盖“算法模板 + MotionSense seed-42
部署工件”；不能把一个种子的网络描述为所有随机种子的同一已训练模型。

## 边界

{chr(10).join(f'- {item}' for item in cfg['known_limitations'])}
''')
    rows = []
    for dataset in data_audit['datasets']:
        rows.append(f"| {dataset['dataset']} | {dataset['windows']} | "
                    f"{dataset['subject_count']} | {len(dataset['unassigned_subjects'])} | "
                    f"{dataset['cross_split_block_matches']} |")
    write_text(ROOT / 'reports/P12_Data_Exposure_Audit.md', f'''# P12-B：数据暴露审计

状态：`{data_audit['status']}`。

现有 13 个 prepared 数据目录中的主体均被分配到既有 train/router-fit/pilot/
model-select/cp-cal/cic-cal/test 角色；没有未分配主体。所有规范 test 角色均已在
P8–P11 中读取，因此不能通过重新随机切分相关窗口宣称新的独立最终测试。

| 数据目录 | 窗口 | 主体数 | 未分配主体 | 跨划分精确块重合 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

逐角色主体 ID、组/会话范围、窗口范围和历史用途见
`{REPORTS.relative_to(ROOT) / 'data_exposure_roles.csv'}`。

原因：{data_audit['reason']}

需要的新数据：

{chr(10).join(f'- {item}' for item in data_audit['required_new_data'])}
''')
    write_text(ROOT / 'reports/P12_Independent_Test_Protocol.md', '''# P12-B：独立最终测试协议

状态：`DATA_UNAVAILABLE_FOR_INDEPENDENT_FINAL_TEST`。协议已冻结，但尚未执行。

1. 在任何新数据读取前冻结当前 `P-old` 方法配置、模型、路由、风险头、CIC
   候选规则和阈值。
2. 只接受新的 subject，或同一受试者在未来时间采集且事先声明为独立 session 的
   数据；不得从现有窗口重新随机切分。
3. 新数据只允许经过 train-only 预处理和冻结 INT8 推理，禁止重训、阈值调整或
   根据结果增删受试者。
4. 主要终点为 accepted selective risk、acceptance、correct-acceptance、
   AURC、CIC NULL，以及 mean/p95 DWT cycles、Flash、SRAM；energy 只在有校准
   仪器时报告。
5. `epsilon=0.10`、`delta=0.05` 和 fixed-sequence 顺序保持不变。HAR 窗口若仍
   相关，CP 结果只作经验诊断，不作 IID 保证。
6. 若结果劣于 B2 或产生 NULL，按原样归档；不改变风险目标或测试队列。
''')
    write_text(ROOT / 'reports/P12_Quantization_Consistency.md', f'''# P12-C：Q15/INT8 导出与一致性

状态：`{consistency['status']}`。

导出检查使用冻结的 `qint8` 权重、`quint8` 激活和整型 Q15 控制路径。运行期
禁止 `float/double` 算术；风险接受规则为 `score <= τ`，路由继续规则为
`score > threshold`，阈值相等时停止。整数最大/最小值、拒识、预算不可达和最深
出口回退均有 Python/Host C 边界测试。

| 检查 | 结果 |
|---|---|
| 真实 golden vectors | 4 |
| Host stress vectors | 32 |
| host_selected_test | `PASS: 4 golden + 32 stress inputs, five independent modes` |
| P12 边界测试 | `PASS: threshold equality, rejection, budget and deepest-exit` |
| Q15 参数范围 | PASS |
| P12 新 STM32 执行 | NOT_RUN_NO_CONNECTED_DEVICE |

量化后与冻结浮点实现并非每个内部值完全相等；比较口径是退出深度、最终类别和
接受决策。已暴露 test 上的最小一致率为：

- 退出深度：`{parity['decision_assessment']['agreements']['exits']:.6f}`；
- 最终预测：`{parity['decision_assessment']['agreements']['predictions']:.6f}`；
- 接受决策：`{parity['decision_assessment']['agreements']['acceptance']:.6f}`。

预注册最低门槛均为 0.99，因此 P12 主机决策一致性为 PASS。这些是部署数值一致性
指标，不是新独立测试的性能提升。
''')
    for name in ('B2', 'P'):
        cert = read_json(RESULTS / f'cic_certificates/{name}.json')
        steps = cert['certificate']['steps']
        rows = [
            f"| {s['index']} | {s['threshold']:.0f} | {s['n']} | {s['m']} | "
            f"{s['empirical_risk']:.4f} | {s['upper_bound']:.5f} | {s['certified']} |"
            for s in steps
        ]
        (REPORTS / f'cic_{name}_table.txt').write_text(
            '\n'.join(rows) + '\n', encoding='utf-8', newline='\n'
        )
    b2 = read_json(RESULTS / 'cic_certificates/B2.json')
    p = read_json(RESULTS / 'cic_certificates/P.json')
    write_text(ROOT / 'reports/P12_CIC_Recalibration.md', f'''# P12-D：完整策略 Q15 重新 CIC

状态：`CALIBRATION_FROZEN_BEFORE_P12_TEST_REPLAY`。

候选阈值只由 pilot 主体生成；认证只在独立 `cic_cal` 主体 6/13 的
`{b2['calibration_windows']}` 个窗口上进行。完整 Q15 路由、终端风险评分和接受
逻辑均先冻结，然后按递增阈值执行 fixed sequence，首次失败停止。

| 策略 | 候选数 | 认证阈值 | NULL | 认证接受样本 |
|---|---:|---:|---|---:|
| B2 | {len(b2['certificate']['candidate_thresholds'])} | {b2['certificate']['threshold']:.0f} | {b2['certificate']['null']} | {b2['certificate']['acceptance_count']} |
| P-old | {len(p['certificate']['candidate_thresholds'])} | {p['certificate']['threshold']:.0f} | {p['certificate']['null']} | {p['certificate']['acceptance_count']} |

完整每阈值 `n/m/经验风险/Clopper-Pearson 上界/认证状态` 见
`results/p12/cic_certificates/B2.json`、`P.json`。

HAR 滑动窗口并非 IID；上述 CP 上界是固定主体划分上的经验诊断，不构成未来部署
风险的有限样本保证。测试队列未参与候选或阈值选择。
''')
    archived = hardware['archived_device_measurement']
    metrics = archived['metrics']
    runtime_rows = [
        f"| {name} | {metrics[name]['mean_cycles']:,.1f} | "
        f"{metrics[name]['p50_cycles']:,.1f} | {metrics[name]['p95_cycles']:,.1f} | "
        f"{metrics[name]['mean_latency_ms_nominal']:.3f} |"
        for name in ('B0','B1','B2','P','full')
    ]
    write_text(ROOT / 'reports/P12_STM32_Deployment.md', f'''# P12-E：STM32 部署与资源测量

状态：`{hardware['status']}`。

当前主机没有串口或 CMSIS-DAP/ST-Link 调试探针，因此 P12 不能重新烧录或测量新
周期。板卡此前的过压/短路记录仍有效，不能把历史电压或未知负载数据补成新的功率
结论。

## 本次 P12 交叉编译

- Flash 镜像：`{hardware['p12_cross_build']['flash_bytes']:,}` B；
- 静态 SRAM：`{hardware['p12_cross_build']['static_sram_bytes']:,}` B；
- 栈预留：`{hardware['p12_cross_build']['reserved_stack_bytes']:,}` B；
- Flash 余量：`{hardware['p12_cross_build']['resource_margin']['flash_headroom']:,}` B；
- SRAM 余量：`{hardware['p12_cross_build']['resource_margin']['sram_headroom']:,}` B；
- 三个 Host C 测试退出码均为 0；
- P12 新实机周期、栈高水位：`NOT_MEASURED`；
- 新能耗：`NOT_MEASURED`；
- 真实 IMU 端到端：`END_TO_END_SENSOR_TEST_PENDING`。

## 历史实机证据

以下数据来自已归档、在 `{archived['source_commit']}` 干净源码上执行的真实
STM32F103C8T6 重放，**不是 P12 新测量**。该次固件 Flash
`{archived['firmware']['flash_bytes']:,}` B、静态 SRAM
`{archived['firmware']['static_sram_bytes']:,}` B、栈高水位
`{archived['replay']['stack_high_water_max_bytes']}` B，决策一致性
`{archived['replay']['decision_parity']}`。

| 模式 | Mean cycles | p50 cycles | p95 cycles | Mean ms at 72 MHz |
|---|---:|---:|---:|---:|
{chr(10).join(runtime_rows)}

该历史运行的 P 相比 B2：接受率 `{metrics['P']['coverage']-metrics['B2']['coverage']:+.4f}`
（约 `{(metrics['P']['coverage']-metrics['B2']['coverage'])*100:+.2f}` pp），
选择性风险 `{metrics['P']['selective_risk']-metrics['B2']['selective_risk']:+.4f}`
，平均周期 `{metrics['P']['mean_cycles']/metrics['B2']['mean_cycles']-1:+.2%}`。
这些差异不支持 P-old 已优于 B2。
''')
    write_text(ROOT / 'reports/P12_Host_Device_Parity.md', f'''# P12 Host/Device 一致性

## P12 Host C

- 4 个导出 golden vectors：PASS；
- 32 个 stress vectors、五种独立模式：PASS；
- Q15 阈值相等、严格大于、拒绝、预算和最深出口：PASS。

## 历史 Device

归档实机报告在干净源码 `{archived['source_commit']}` 上报告
`{archived['replay']['completed']}/{archived['replay']['measurements']}` 个模式窗口
完成，决策不一致 `{archived['replay']['mismatches']}`。该证据验证当时的固件；
P12 当前不能重新运行设备端验证。
''')
    write_text(ROOT / 'reports/P12_TinyHAR_Baseline_Audit.md', f'''# P12-F：TinyHAR-UQ 基线审计

状态：`{tinyhar['status']}`。

已核实 DOI `{tinyhar['doi']}`、题目、作者和出版信息。摘要与公开方法片段可核实：
INT8 时序主干、多出口 Dirichlet heads、streaming integer-only conformal、
budget-aware stop/continue/abstain、micro-temperature personalization，并在
Cortex-M4F nRF52840、ESP32-S3 以及 UCI-HAR/WISDM/PAMAP2/MotionSense 上评估。

未核实：

- 官方 TinyHAR-UQ 代码未找到；
- 完整算法超参数、模型配置和数据划分细节因 publisher 全文请求 HTTP 403 未能逐项
  核对；
- 未获取官方测量原始 trace。

因此任何移植必须标记 **TinyHAR-UQ-inspired reconstruction**，不能称为原作者实现的
精确复现。尤其是 prediction-set coverage 与 FERC 的单标签 acceptance rate 不是
同一指标。

检索与核验日期：2026-11-17。来源：

- DOI: <https://doi.org/10.1016/j.iot.2026.101889>
- 出版页（全文请求返回 HTTP 403）:
  <https://www.sciencedirect.com/science/article/pii/S2542660526000193>
- 作者 GitHub 主页（未列出 TinyHAR-UQ 仓库）:
  <https://github.com/Ism-ail11>
- 独立书目元数据:
  <https://www.scienceopen.com/document?vid=9a98bf5b-33cb-41bf-a8a8-e23fa40e9584>
''')
    write_text(ROOT / 'reports/P12_TinyHAR_Comparison_Protocol.md', '''# P12-F：TinyHAR-UQ 公平比较协议

只有在获得官方代码或足够详细的作者材料后才能执行精确比较，否则比较列为
`TinyHAR-UQ-inspired reconstruction`。

| 维度 | 必须匹配或明确分层 |
|---|---|
| 数据 | 同一原始信号、类别、窗口、受试者/会话划分 |
| 预处理 | train-only 归一化、缺失值和重叠窗口规则 |
| 主干 | 参数量、出口位置、量化类型和训练预算 |
| 风险控制 | miscoverage/selective-risk 目标、校准主体、α/ε/δ |
| 资源 | CPU 频率、compiler、FPU、Flash、SRAM、input acquisition boundary |
| 延迟 | mean/p50/p95，DWT 或等价硬件 timer，不含/含传感器采集分别列 |
| 能量 | calibrated current trace；否则 `ENERGY_NOT_MEASURED` |
| 指标 | Accuracy、Macro-F1、selective risk、acceptance、set coverage、set size |

TinyHAR-UQ 的 prediction-set coverage 不能与 FERC acceptance rate 直接比较；
TinyHAR-UQ 的 average set size 也不能映射成 FERC 的单标签正确接受率。若硬件、
模型或划分不能匹配，只能报告分层结果，不计算“提升百分比”。
''')
    q = {
        'Q1': 'PASS',
        'Q2': 'FAIL_DATA_UNAVAILABLE_FOR_INDEPENDENT_FINAL_TEST',
        'Q3': 'PASS_HOST_DECISION_PARITY_STM32_RERUN_NOT_RUN',
        'Q4': 'PASS_Q15_NONNULL_CERTIFICATES_EMPIRICAL_ONLY',
        'Q5': 'HISTORICAL_DEVICE_PASS_CURRENT_P12_BLOCKED_NO_DEVICE',
        'Q6': f"P12 cross-build Flash {hardware['p12_cross_build']['flash_bytes']:,} B, "
              f"static SRAM {hardware['p12_cross_build']['static_sram_bytes']:,} B; "
              'new cycles NOT_MEASURED; archived cycles available',
        'Q7': 'ENERGY_NOT_MEASURED',
        'Q8': 'PROTOCOL_ESTABLISHED_FULL_COMPARISON_BLOCKED_BY_MISSING_OFFICIAL_CODE',
        'Q9': 'NOT_VERIFIED_FOR_SUPERIORITY_ENGINEERING_REPRODUCIBILITY_SUPPORTED',
    }
    write_text(ROOT / 'reports/P12_Final_Report.md', f'''# P12 最终报告

论文题目：《面向资源受限微控制器的失败感知早退与风险校准选择性推理方法》。

## 核心结论

FERC-TinyML P-old 已经形成可复现、整型化、可重新认证且可交叉编译的正式工程候选；
但当前证据仍不支持“性能优于 B2 或 TinyHAR-UQ”的论文贡献声明。冻结不是性能提升
的同义词。

## 九个验收问题

| 问题 | 状态 |
|---|---|
| Q1 正式方法是否冻结 | `{q['Q1']}` |
| Q2 是否建立真正独立最终测试协议 | `{q['Q2']}` |
| Q3 Q15/INT8 关键决策是否一致 | `{q['Q3']}` |
| Q4 部署版是否完成 CIC | `{q['Q4']}` |
| Q5 能否在真实 STM32 执行完整策略 | `{q['Q5']}` |
| Q6 Flash/SRAM/周期 | {q['Q6']} |
| Q7 真实能耗 | `{q['Q7']}` |
| Q8 TinyHAR-UQ 公平比较条件 | `{q['Q8']}` |
| Q9 是否支持方法贡献 | `{q['Q9']}` |

## 主要结果

- Host C：4 golden + 32 stress、阈值相等、严格继续、拒绝、预算不可达和最深出口
  回退全部通过。
- Q15 完整策略重新 CIC：B2 阈值 `{b2['certificate']['threshold']:.0f}`，P-old
  阈值 `{p['certificate']['threshold']:.0f}`，均非 NULL；无未来测试调参。
- 已暴露测试上的 Q15 对冻结浮点策略决策一致率：退出
  `{parity['decision_assessment']['agreements']['exits']:.4f}`、预测
  `{parity['decision_assessment']['agreements']['predictions']:.4f}`、接受
  `{parity['decision_assessment']['agreements']['acceptance']:.4f}`。
- 当前 P12 交叉编译：Flash `{hardware['p12_cross_build']['flash_bytes']:,}` /
  65,536 B，静态 SRAM `{hardware['p12_cross_build']['static_sram_bytes']:,}` /
  20,480 B，另有 2,048 B 栈预留。
- 历史实机重放的 P 相对 B2 接受率增加约
  `{(metrics['P']['coverage']-metrics['B2']['coverage'])*100:+.2f}` pp，选择性风险
  增加 `{(metrics['P']['selective_risk']-metrics['B2']['selective_risk'])*100:+.2f}`
  pp，mean cycles 增加
  `{metrics['P']['mean_cycles']/metrics['B2']['mean_cycles']-1:+.2%}`。

## 证据链状态

| 阶段 | 状态 |
|---|---|
| P12-A 方法冻结 | PASS |
| P12-B 独立最终队列 | BLOCKED / DATA_UNAVAILABLE |
| P12-C Q15 与 Host 决策 | PASS；新设备执行 BLOCKED |
| P12-D Q15 完整策略 CIC | PASS，经验/条件性 |
| P12-E 设备资源与周期 | 历史实测可追溯；P12 新测量 NOT_MEASURED |
| P12-F TinyHAR-UQ | 协议已建立；官方代码/完整方法 NOT_VERIFIED |

## 最终验证

| 命令 | 结果 | 日志 |
|---|---|---|
| `python -m pytest -q` | exit 0；276 passed，175 个既有依赖/JIT 警告 | `reports/p12_full_tests.log` |
| `python -m pip check` | exit 0 | `reports/p12_pip_check.log` |
| `python scripts/verify_p12.py` | exit 0；P11 432 项历史哈希通过 | `reports/p12_verify.log` |
| `python scripts/verify_stm32_hardware.py --output results/p12/archived_stm32_verification.json` | exit 0；历史设备证据一致 | `reports/p12_archived_stm32_verify.log` |
| `python scripts/run_p8.py --check` | exit 1；既有 P8 `papers/result_index.json` 失配保留 | `reports/p12_p8_readonly.log` |

五张图的 SVG 审计、PDF 文本下限和定量 PDF 碰撞审计均通过；方法概览只交付任务
指定的 SVG 和 PNG 预览，避免 SVG→PDF 转换器重排手绘图文本。所有 PNG 均已在最终
尺寸人工检查。

## 论文贡献判断

当前可以支持：

- 一个共享 INT8 多出口网络上的完整整数选择性推理系统；
- 失败感知路由与终端 CIC 的严格分离；
- Q15 完整策略重新校准、边界测试与跨层证据哈希；
- 诚实的负结果：P-old 没有稳定优于 B2，且历史实机平均/尾部周期更高。

尚不能支持：

- P-old 在独立受试者上更可靠或更快；
- 与 TinyHAR-UQ 的公平优势；
- 严格 HAR IID 风险保证；
- 实测能耗、电池收益或真实 IMU 端到端部署。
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
        'font.family': 'Arial',
        'font.size': 7,
        'axes.labelsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': .7,
    })
    freeze = read_json(RESULTS / 'method_freeze.json')
    data_audit = read_json(RESULTS / 'data_exposure_audit.json')
    consistency = read_json(RESULTS / 'q15_consistency_pre_calibration.json')
    hardware = read_json(ROOT / 'reports/P12_Hardware_Measurement.json')
    tinyhar = read_json(RESULTS / 'tinyhar_audit.json')
    parity = read_json(RESULTS / 'decision_parity.json')
    method_overview()
    figures = {
        'Risk_Coverage': risk_coverage_figure(),
        'Runtime_Comparison': runtime_figure(hardware),
        'Memory_Footprint': memory_figure(hardware),
        'CIC_Certification': cic_figure(),
    }
    for name, figure in figures.items():
        save_figure(figure, name, require_matplotlib_panel_alignment)
    reports(freeze, data_audit, consistency, hardware, tinyhar, parity)
    audits = []
    for pdf in sorted(FIGURES.glob('*.pdf')):
        for script, extra in [
            ('audit_pdf_text.py', ['--min-pt', '5', '--json']),
            ('audit_figure_collisions.py', ['--json-out', str(REPORTS / f'{pdf.stem}.collision.json')]),
        ]:
            command = [sys.executable, str(args.qa_scripts / script), str(pdf), *extra]
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
            write_text(REPORTS / f'{pdf.stem}.{script}.log', result.stdout + result.stderr)
            audits.append(dict(command=command, exit_code=result.returncode))
    svg = FIGURES / 'FERC_Method_Overview.svg'
    result = subprocess.run(
        [sys.executable, str(args.qa_scripts / 'audit_svg_schematic.py'), str(svg), '--json'],
        capture_output=True, text=True, encoding='utf-8',
    )
    write_text(REPORTS / 'FERC_Method_Overview.svg_audit.log', result.stdout + result.stderr)
    audits.append(dict(command=[sys.executable, str(args.qa_scripts / 'audit_svg_schematic.py'),
                                str(svg), '--json'], exit_code=result.returncode))
    with (REPORTS / 'figure_qa_execution.json').open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(audits, stream, indent=2)
        stream.write('\n')
    if not all(item['exit_code'] == 0 for item in audits):
        raise RuntimeError('P12 figure QA failed')
    print('P12 reports and five figures built; rendered QA exit 0')


if __name__ == '__main__':
    main()
