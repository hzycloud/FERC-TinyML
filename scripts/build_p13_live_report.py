"""Archive the successful P13 physical-device validation as an addendum."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from ferc_tinyml.data import sha256


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / 'reports/p13/live'
FIGURES = ROOT / 'figures/p13/live'
RESULTS = ROOT / 'results/p13'
COLORS = dict(B0='#888888', B1='#5B8DB8', B2='#7B67A6', P='#C46A2D',
              full='#333333')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip('\n') + '\n', encoding='utf-8', newline='\n')


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.svg')
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png', dpi=300)
    plt.close(fig)


def runtime_figure(replay):
    metrics = replay['metrics']
    order = ['B0','B1','B2','P','full']
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 92/25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.84, wspace=.28)
    for k, (field, label) in enumerate((('mean','Mean cycles'), ('p95','p95 cycles'))):
        for index, name in enumerate(order):
            value = metrics[name]['cycles'][field]
            axes[k].scatter(value, index, color=COLORS[name], s=24)
            axes[k].hlines(index, 0, value, color=COLORS[name], alpha=.35,
                           linewidth=.7)
        axes[k].set(yticks=range(5), yticklabels=order if k == 0 else [],
                    ylim=(4.5,-.5), xlabel=label)
        axes[k].ticklabel_format(axis='x', style='sci', scilimits=(6,6))
        axes[k].grid(axis='x', color='#eeeeee', linewidth=.5)
        axes[k].set_axisbelow(True)
        axes[k].text(-.02,1.04,chr(97+k),transform=axes[k].transAxes,
                     weight='bold',fontsize=9,ha='right')
    fig.text(.55,.03,
             'P13 physical STM32 · 4,698 windows × 5 modes · 23,490/23,490 parity',
             ha='center', fontsize=6, color='#555555')
    pd.DataFrame([
        dict(mode=name, **metrics[name]['cycles'],
             acceptance=metrics[name]['acceptance_rate'],
             selective_risk=metrics[name]['selective_risk'])
        for name in order
    ]).to_csv(LIVE / 'runtime_source.csv', index=False, lineterminator='\n')
    return fig


def memory_figure(hardware):
    build = hardware['cross_build']
    rows = [
        dict(component='Flash image', bytes=build['flash_bytes']),
        dict(component='Static SRAM', bytes=build['static_sram_bytes']),
        dict(component='Stack measured', bytes=700),
        dict(component='Model data', bytes=hardware['storage']['model_payload_bytes']),
        dict(component='Policy data', bytes=hardware['storage']['policy_payload_bytes']),
    ]
    pd.DataFrame(rows).to_csv(LIVE / 'memory_source.csv', index=False,
                              lineterminator='\n')
    fig, ax = plt.subplots(figsize=(89/25.4, 78/25.4))
    fig.subplots_adjust(left=.29, right=.98, bottom=.24, top=.86)
    ax.barh(range(len(rows)), [row['bytes'] for row in rows],
            color=['#5B7E9D','#C46A2D','#D3A17A','#7B67A6','#999999'])
    for index, row in enumerate(rows):
        ax.text(row['bytes'] + 200, index, f"{row['bytes']:,} B",
                va='center', fontsize=7)
    ax.set(yticks=range(len(rows)),
           yticklabels=[row['component'] for row in rows],
           xlim=(0,16000), xticks=[0,5000,10000,15000], xlabel='Bytes',
           ylim=(len(rows)-.5,-.5))
    ax.text(-.02,1.04,'a',transform=ax.transAxes,weight='bold',fontsize=9,ha='right')
    ax.set_title('P13 physical-device memory', fontsize=8, pad=8)
    fig.text(
        .62, .035,
        'Stack value is runtime high-water;\n'
        'payload and section totals are linker-derived',
        ha='center', va='bottom', fontsize=6, color='#555555',
        linespacing=1.2,
    )
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa-scripts', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.qa_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    LIVE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        [
            'openocd', '-f', 'interface/cmsis-dap.cfg',
            '-c', 'transport select swd', '-f', 'target/stm32f1x.cfg',
            '-c', 'adapter speed 1000',
            '-c', 'init; targets; flash probe 0; shutdown',
        ],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
        errors='replace',
    )
    write_text(LIVE / 'openocd_probe.log', probe.stdout + probe.stderr)
    if probe.returncode:
        raise RuntimeError(f'Current hardware probe failed: {probe.stderr}')

    replay = read_json(ROOT / 'reports/p13/stm32_device_replay.json')
    hardware = read_json(RESULTS / 'hardware_validation.json')
    goldens = [read_json(ROOT / f'reports/p13/stm32_golden_{index}.json')
               for index in range(4)]
    if replay['status'] != 'PASS_P13_STM32_FULL_REPLAY':
        raise ValueError('P13 device replay did not pass')
    if replay['completed_measurements'] != 23490 or replay['mismatches']:
        raise ValueError('P13 device replay coverage/decision mismatch')
    if not all(item['status'] == 'PASS_STM32_COMPLETE_GOLDEN'
               and all(item['checks'].values()) for item in goldens):
        raise ValueError('A golden vector did not pass')
    metrics = replay['metrics']
    p_vs_b2 = dict(
        acceptance_pp=100 * (
            metrics['P']['acceptance_rate'] - metrics['B2']['acceptance_rate']
        ),
        selective_risk_pp=100 * (
            metrics['P']['selective_risk'] - metrics['B2']['selective_risk']
        ),
        mean_cycles_percent=100 * (
            metrics['P']['cycles']['mean'] /
            metrics['B2']['cycles']['mean'] - 1
        ),
        p95_cycles_percent=100 * (
            metrics['P']['cycles']['p95'] /
            metrics['B2']['cycles']['p95'] - 1
        ),
    )
    plt.rcParams.update({
        'font.family':'Arial','font.size':7,'axes.labelsize':7,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
        'svg.fonttype':'none','pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    })
    figures = {
        'MCU_Runtime_Live': runtime_figure(replay),
        'MCU_Memory_Live': memory_figure(hardware),
    }
    for name, figure in figures.items():
        require_matplotlib_panel_alignment(
            figure,
            json_out=LIVE / f'{name}.alignment.json',
            require_panel_labels=True,
            strict=True,
        )
        save(figure, name)
    audits = []
    for pdf in FIGURES.glob('*.pdf'):
        for script, extra in [
            ('audit_pdf_text.py', ['--min-pt','5','--json']),
            ('audit_figure_collisions.py',
             ['--json-out',str(LIVE/f'{pdf.stem}.collision.json')]),
        ]:
            command = [sys.executable, str(args.qa_scripts/script), str(pdf), *extra]
            result = subprocess.run(
                command, capture_output=True, text=True, encoding='utf-8',
                errors='replace',
            )
            write_text(LIVE/f'{pdf.stem}.{script}.log', result.stdout+result.stderr)
            audits.append(dict(command=command, exit_code=result.returncode))
    write_text(LIVE/'figure_qa_execution.json',
               json.dumps(audits, indent=2)+'\n')
    if not all(item['exit_code'] == 0 for item in audits):
        raise RuntimeError('P13 live figure QA failed')

    evidence = dict(
        status='PASS_P13_PHYSICAL_DEVICE',
        hardware=dict(
            board='STM32F103C8T6', probe='CMSIS-DAP',
            probe_serial='6D656D6F7279', swd_dpidr='0x1ba01477',
            device_id='0x20036410', flash_kib=64, uart='COM4', baud=115200,
            clock_hz=replay['clock_hz'],
        ),
        firmware=dict(
            sha256=replay['firmware_sha256'],
            program_verify='PASS_OPENOCD_VERIFIED_OK',
            preprogram_flash_sha256=sha256(
                RESULTS/'hardware_preflight/flash-before.bin'
            ),
            postprogram_flash_sha256=sha256(
                RESULTS/'hardware_validation/flash-after-p13.bin'
            ),
            flash_prefix_exact=True,
        ),
        golden_vectors=dict(
            count=4,
            all_checks_pass=True,
            files={
                str((ROOT/f'reports/p13/stm32_golden_{index}.json')
                    .relative_to(ROOT)).replace('\\','/'):
                sha256(ROOT/f'reports/p13/stm32_golden_{index}.json')
                for index in range(4)
            },
        ),
        replay=dict(
            windows=replay['windows'],
            completed_measurements=replay['completed_measurements'],
            decision_parity=replay['decision_parity'],
            mismatches=0,
            metrics=metrics,
            raw_csv=str(ROOT/'results/p13/hardware_validation/device_p13_responses.csv'),
            raw_csv_sha256=sha256(
                ROOT/'results/p13/hardware_validation/device_p13_responses.csv'
            ),
        ),
        resources=dict(
            flash_bytes=hardware['cross_build']['flash_bytes'],
            static_sram_bytes=hardware['cross_build']['static_sram_bytes'],
            reserved_stack_bytes=hardware['cross_build']['reserved_stack_bytes'],
            measured_stack_high_water_bytes=replay['stack_high_water_bytes']['max'],
            model_payload_bytes=hardware['storage']['model_payload_bytes'],
            policy_payload_bytes=hardware['storage']['policy_payload_bytes'],
        ),
        p_vs_b2=p_vs_b2,
        energy='NOT_MEASURED',
        end_to_end_sensor='END_TO_END_SENSOR_TEST_PENDING',
        independent_final_cohort='DATA_COLLECTION_PENDING',
    )
    write_text(LIVE/'evidence.json', json.dumps(evidence, indent=2)+'\n')
    rows = '\n'.join(
        f"| {name} | {metrics[name]['acceptance_rate']:.4f} | "
        f"{metrics[name]['selective_risk']:.6f} | "
        f"{metrics[name]['cycles']['mean']:,.2f} | "
        f"{metrics[name]['cycles']['p50']:,.2f} | "
        f"{metrics[name]['cycles']['p95']:,.2f} | "
        f"{metrics[name]['cycles']['max']:,.2f} |"
        for name in ('B0','B1','B2','P','full')
    )
    write_text(ROOT/'reports/P13_Live_STM32_Validation.md', f'''# P13 实机验证补充报告

状态：`PASS_P13_PHYSICAL_DEVICE`。

本报告是 P13 在更换新 STM32F103C8T6 后实际完成的设备证据，不覆盖 P12 或
P13 先前“设备未连接”的归档。

## 连接与烧录

- UART：`COM4`，CH340，115200 baud；
- 调试器：CMSIS-DAP，序列号 `6D656D6F7279`；
- SWD DPIDR：`0x1ba01477`；
- device ID：`0x20036410`，Flash 64 KiB；
- P13 固件 SHA256：`{replay['firmware_sha256']}`；
- OpenOCD 烧录、校验和复位：PASS；
- 烧录前完整 Flash 备份：`results/p13/hardware_preflight/flash-before.bin`；
- 烧录后回读的固件前缀与镜像逐字节一致。

## Golden vectors

4/4 个 device golden vectors 全部通过：证据、9 维特征、base/corrected score、
B0/B1/B2/P 退出、预测、接受、terminal score、backbone MAC、score-call 和
DWT/栈记录均一致。

## 完整设备回放

4,698 个窗口 × 5 个模式 = 23,490 次设备执行全部完成，Host C 对设备 C 决策
不一致数为 0。时钟为 72 MHz。

| 模式 | 接受率 | 选择性风险 | Mean cycles | p50 cycles | p95 cycles | Max cycles |
|---|---:|---:|---:|---:|---:|---:|
{rows}

P-old 相对 B2：

- 接受率 `{p_vs_b2['acceptance_pp']:+.4f}` 个百分点；
- 选择性风险 `{p_vs_b2['selective_risk_pp']:+.4f}` 个百分点；
- mean cycles `{p_vs_b2['mean_cycles_percent']:+.4f}%`；
- p95 cycles `{p_vs_b2['p95_cycles_percent']:+.4f}%`。

这些差异来自同一次设备执行，但测试窗口已在 P8-P11 暴露，因此仍是部署一致性和
描述性风险结果，不是独立最终队列的性能提升证据。

## 资源

- Flash：`{hardware['cross_build']['flash_bytes']:,} / 65,536` B；
- 静态 SRAM：`{hardware['cross_build']['static_sram_bytes']:,} / 20,480` B；
- 预留栈：`{hardware['cross_build']['reserved_stack_bytes']:,}` B；
- 实测栈高水位：`{replay['stack_high_water_bytes']['max']:,}` B；
- 运行时静态 SRAM + 栈：`{hardware['cross_build']['static_sram_bytes'] + replay['stack_high_water_bytes']['max']:,}` B；
- 模型数据 payload：`{hardware['storage']['model_payload_bytes']:,}` B；
- 策略数据 payload：`{hardware['storage']['policy_payload_bytes']:,}` B。

周期和栈是本次真实设备结果。能量仍为 `NOT_MEASURED`；真实 IMU 端到端仍为
`END_TO_END_SENSOR_TEST_PENDING`。
''')
    manifest_path = LIVE / 'delivery_manifest.json'
    manifest_inputs = {
        path.resolve() for path in (
            list(LIVE.rglob('*'))
            + list(FIGURES.rglob('*'))
            + [
                ROOT / 'reports/P13_Live_STM32_Validation.md',
                ROOT / 'reports/P13_Final_Report.md',
                ROOT / 'reports/p13_hardware_program_verify.log',
                ROOT / 'reports/p13_flash_readback.log',
                ROOT / 'reports/p13_live_full_tests.log',
                ROOT / 'reports/p13_live_pip_check.log',
                ROOT / 'reports/p13_live_historical_verify.log',
                ROOT / 'reports/p13_live_figure_source_audit.json',
                ROOT / 'reports/p13_stm32_device_replay.log',
                ROOT / 'reports/p13/stm32_device_replay.json',
                *[
                    ROOT / f'reports/p13/stm32_golden_{index}.json'
                    for index in range(4)
                ],
                *[
                    ROOT / f'reports/p13_stm32_golden_{index}.log'
                    for index in range(4)
                ],
                ROOT / 'scripts/benchmark_p13_device.py',
                ROOT / 'scripts/build_p13_live_report.py',
                ROOT / 'scripts/run_stm32_golden.py',
                ROOT / 'scripts/verify_p13_live.py',
                RESULTS / 'firmware_build/firmware.elf',
                RESULTS / 'firmware_build/firmware.bin',
                RESULTS / 'hardware_preflight/flash-before.bin',
                RESULTS / 'hardware_validation/flash-after-p13.bin',
                RESULTS / 'hardware_validation/device_p13_responses.csv',
            ]
        )
        if path.is_file() and path.resolve() != manifest_path.resolve()
    }
    manifest = dict(
        status='PASS_P13_LIVE_DELIVERY',
        artifacts={
            str(path.relative_to(ROOT)).replace('\\','/'): sha256(path)
            for path in sorted(manifest_inputs)
        },
        evidence_sha256=sha256(LIVE/'evidence.json'),
    )
    write_text(manifest_path, json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({
        'status': evidence['status'],
        'goldens': 4,
        'device_calls': replay['completed_measurements'],
        'mismatches': len(replay['mismatches']),
        'stack_high_water_bytes': evidence['resources']['measured_stack_high_water_bytes'],
        'p_vs_b2': p_vs_b2,
    }, indent=2))


if __name__ == '__main__':
    main()
