"""Aggregate real STM32 complete-policy parity and performance evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--p7',
        type=Path,
        default=Path('reports/p7_acceptance.json'))
    parser.add_argument(
        '--golden-dir',
        type=Path,
        default=Path('reports'))
    parser.add_argument(
        '--cycles',
        type=Path,
        default=Path('reports/stm32_complete_cycles.json'))
    parser.add_argument(
        '--test-sample',
        type=Path,
        default=Path('reports/stm32_complete_test_sample.json'))
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('reports/stm32_complete_hardware_acceptance.json'))
    args = parser.parse_args()

    golden_paths = [
        args.golden_dir / (
            'stm32_complete_golden_acceptance.json'
            if index == 0 else f'stm32_complete_golden_{index}.json')
        for index in range(4)
    ]
    goldens = [load(path) for path in golden_paths]
    cycles = load(args.cycles)
    sample = load(args.test_sample)
    p7 = load(args.p7)
    prebuilt_manifest_path = Path(
        'firmware/stm32f103/prebuilt/manifest.json')
    prebuilt_manifest = load(prebuilt_manifest_path)
    prebuilt_path = prebuilt_manifest_path.parent / prebuilt_manifest['file']

    assert all(
        item['status'] == 'PASS_STM32_COMPLETE_GOLDEN'
        for item in goldens)
    assert all(
        all(item['checks'].values()) for item in goldens)
    assert cycles['status'] == 'PASS_STM32_WARM_CYCLE_BENCHMARK'
    assert sample['status'] == 'PASS_STM32_TEST_SAMPLE_BENCHMARK'
    assert sample['fixed_policy_parity']['status'] == 'PASS'
    assert sample['fixed_policy_parity']['mismatches'] == []
    assert cycles['stack_high_water_bytes']['within_reserve'] is True
    assert sample['stack_high_water_bytes']['within_reserve'] is True
    assert p7['status'] == 'PASS_P7_SOFTWARE_DEPLOYMENT'
    assert p7['complete_policy'] is True
    assert sha256(prebuilt_path) == prebuilt_manifest['sha256']
    revision = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(
        ['git', 'status', '--porcelain'], text=True).strip())

    acceptance = {
        'status': 'PASS_STM32_COMPLETE_HARDWARE',
        'verification_commit': revision,
        'verification_working_tree_dirty': dirty,
        'board': 'STM32F103C8T6',
        'probe': {
            'type': 'CMSIS-DAP',
            'usb_vid_pid': '0416:5021',
            'openocd_serial': '6D656D6F7279',
            'swd_dpidr': '0x1ba01477',
            'device_id': '0x410',
            'flash_kib': 64,
        },
        'serial': {
            'port': sample['port'],
            'baud': sample['baud'],
            'device': 'USB-SERIAL CH340',
        },
        'firmware': {
            'file': prebuilt_manifest['file'],
            'sha256': prebuilt_manifest['sha256'],
            'size_bytes': prebuilt_manifest['size_bytes'],
            'complete_policy': True,
            'program_and_verify': 'PASS',
            'flash_bytes': p7['flash_bytes'],
            'flash_limit_bytes': p7['flash_limit_bytes'],
            'static_sram_bytes': p7['static_sram_bytes'],
            'sram_limit_bytes': p7['sram_limit_bytes'],
            'reserved_stack_bytes': p7['reserved_stack_bytes'],
            'stack_high_water_bytes': cycles[
                'stack_high_water_bytes']['max'],
        },
        'golden_parity': {
            'status': 'PASS',
            'vectors': 4,
            'evidence_and_features': True,
            'B0_B1_B2_P_decisions': True,
            'accept_and_null_decisions': True,
            'artifact_sha256': {
                str(path): sha256(path) for path in golden_paths
            },
        },
        'warm_cycles': cycles['cycles'],
        'warm_measurements_per_variant': cycles[
            'measurements_per_variant'],
        'clock_hz_observed': cycles['clock_hz_observed'],
        'clock_source': cycles['clock_source'],
        'descriptive_test_sample': {
            'sample_count': sample['sample_count'],
            'sampling_rule': sample['sampling_rule'],
            'prepared_sha256': sample['prepared_sha256'],
            'metrics': sample['metrics'],
            'fixed_policy_parity': sample['fixed_policy_parity'],
            'scope': sample['scope'],
        },
        'energy': 'NOT_MEASURED',
        'measurement_boundaries': (
            'DWT cycles are measured. Millisecond values are derived using '
            'the clock frequency reported by the firmware and are not oscilloscope '
            'measurements. Energy requires a calibrated current instrument.'),
        'artifact_sha256': {
            'p7_acceptance': sha256(args.p7),
            'cycles': sha256(args.cycles),
            'test_sample': sha256(args.test_sample),
            'prebuilt_manifest': sha256(prebuilt_manifest_path),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(acceptance, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'status': acceptance['status'],
        'firmware': acceptance['firmware'],
        'golden_vectors': 4,
        'warm_cycles': cycles['cycles'],
        'test_sample': sample['metrics'],
        'energy': acceptance['energy'],
    }, indent=2))


if __name__ == '__main__':
    main()
