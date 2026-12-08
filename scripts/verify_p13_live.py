"""Verify the P13 physical-device addendum and its sealed artifacts."""
import argparse
import json
from pathlib import Path
import subprocess

from ferc_tinyml.data import sha256, verify_file


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / 'reports/p13/live'
FIGURES = ROOT / 'figures/p13/live'
FULL_REPLAY = ROOT / 'reports/p13/stm32_device_replay.json'
RAW_REPLAY = ROOT / 'results/p13/hardware_validation/device_p13_responses.csv'
FIRMWARE_BIN = ROOT / 'results/p13/firmware_build/firmware.bin'
FIRMWARE_ELF = ROOT / 'results/p13/firmware_build/firmware.elf'
FLASH_BEFORE = ROOT / 'results/p13/hardware_preflight/flash-before.bin'
FLASH_AFTER = ROOT / 'results/p13/hardware_validation/flash-after-p13.bin'
OLD_P13_MANIFEST = ROOT / 'reports/p13/delivery_manifest.json'
LIVE_MANIFEST = LIVE / 'delivery_manifest.json'
EXPECTED_FIRMWARE_BIN_SHA256 = (
    '3d1a2b7f2bdb571e8d03dd8951c101e67c426bf6762484bd02dba543849aab76'
)
EXPECTED_FIRMWARE_ELF_SHA256 = (
    '73fd50bec4ddbe6e5d2fc9206721027ddea2d277bf72eb80f14abd6b97c79c57'
)
EXPECTED_FLASH_BEFORE_SHA256 = (
    '4475b2f1e253b6131b0bddf6fb69439aa221298ef77e0ed8548b67ba3446b1be'
)
EXPECTED_OLD_P13_MANIFEST_SHA256 = (
    '84355473901184dc9834756f0d9caaed7f6e268ca2e05ae4d98c8897b4c42ce6'
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_old_p13_manifest():
    current = sha256(OLD_P13_MANIFEST)
    assert current == EXPECTED_OLD_P13_MANIFEST_SHA256
    head = subprocess.check_output(
        ['git', 'show', 'HEAD:reports/p13/delivery_manifest.json'],
        cwd=ROOT,
    )
    import hashlib
    assert hashlib.sha256(head).hexdigest() == current


def verify_goldens(evidence):
    checked = 0
    for index in range(4):
        path = ROOT / f'reports/p13/stm32_golden_{index}.json'
        golden = read_json(path)
        assert golden['status'] == 'PASS_STM32_COMPLETE_GOLDEN'
        assert golden['golden_index'] == index
        assert golden['checks'] and all(golden['checks'].values())
        assert golden['response']['clock_hz'] == 72_000_000
        assert golden['hardware']['clock_hz'] == 72_000_000
        assert golden['hardware']['cycles'] == 'MEASURED_DWT'
        assert (
            golden['hardware']['latency']
            == 'DERIVED_FROM_REPORTED_CLOCK'
        )
        relative = path.relative_to(ROOT).as_posix()
        assert (
            evidence['golden_vectors']['files'][relative]
            == sha256(path)
        )
        checked += 1
    assert evidence['golden_vectors']['count'] == checked == 4
    assert evidence['golden_vectors']['all_checks_pass'] is True
    return checked


def verify_replay(evidence):
    replay = read_json(FULL_REPLAY)
    assert replay['status'] == 'PASS_P13_STM32_FULL_REPLAY'
    assert replay['windows'] == 4_698
    assert replay['completed_measurements'] == 23_490
    assert replay['requested_measurements'] == 23_490
    assert replay['decision_parity'] == 'PASS'
    assert replay['mismatches'] == []
    assert replay['clock_hz'] == 72_000_000
    assert replay['stack_high_water_bytes'] == {
        'min': 700, 'max': 700, 'reserved': 2_048,
    }
    assert replay['firmware_sha256'] == EXPECTED_FIRMWARE_BIN_SHA256
    assert sha256(FIRMWARE_BIN) == EXPECTED_FIRMWARE_BIN_SHA256
    assert sha256(FIRMWARE_ELF) == EXPECTED_FIRMWARE_ELF_SHA256
    assert sha256(FLASH_BEFORE) == EXPECTED_FLASH_BEFORE_SHA256
    assert sha256(RAW_REPLAY) == replay['raw_csv_sha256']
    assert replay['energy'] == 'NOT_MEASURED'
    assert evidence['replay']['completed_measurements'] == 23_490
    assert evidence['replay']['mismatches'] == 0
    assert evidence['replay']['decision_parity'] == 'PASS'
    assert evidence['replay']['raw_csv_sha256'] == sha256(RAW_REPLAY)

    with RAW_REPLAY.open(encoding='utf-8', newline='') as handle:
        measured_rows = sum(1 for _ in handle) - 1
    assert measured_rows == 23_490

    firmware = FIRMWARE_BIN.read_bytes()
    flash_after = FLASH_AFTER.read_bytes()
    assert len(firmware) == 11_542
    assert flash_after[:len(firmware)] == firmware
    assert evidence['firmware']['flash_prefix_exact'] is True
    assert (
        evidence['firmware']['postprogram_flash_sha256']
        == sha256(FLASH_AFTER)
    )

    metrics = replay['metrics']
    expected_p_vs_b2 = {
        'acceptance_pp': 100 * (
            metrics['P']['acceptance_rate']
            - metrics['B2']['acceptance_rate']
        ),
        'selective_risk_pp': 100 * (
            metrics['P']['selective_risk']
            - metrics['B2']['selective_risk']
        ),
        'mean_cycles_percent': 100 * (
            metrics['P']['cycles']['mean']
            / metrics['B2']['cycles']['mean'] - 1
        ),
        'p95_cycles_percent': 100 * (
            metrics['P']['cycles']['p95']
            / metrics['B2']['cycles']['p95'] - 1
        ),
    }
    for name, value in expected_p_vs_b2.items():
        assert abs(evidence['p_vs_b2'][name] - value) < 1e-12
    return replay


def verify_figures():
    for stem in ('MCU_Runtime_Live', 'MCU_Memory_Live'):
        for suffix in ('svg', 'pdf', 'png'):
            assert (FIGURES / f'{stem}.{suffix}').is_file()
        collision = read_json(LIVE / f'{stem}.collision.json')
        assert collision['verdict'] == 'PASS'
        assert collision['summary']['fail'] == 0
        assert collision['summary']['warn'] == 0
        alignment = read_json(LIVE / f'{stem}.alignment.json')
        assert alignment['verdict'] in {'PASS', 'NOT APPLICABLE'}
        text = read_json(LIVE / f'{stem}.audit_pdf_text.py.log')
        assert text['auditable'] is True
        assert text['minimum_found_pt'] >= 5
        assert text['below_minimum_count'] == 0
    qa = read_json(LIVE / 'figure_qa_execution.json')
    assert len(qa) == 4
    assert all(item['exit_code'] == 0 for item in qa)


def verify_live_manifest(evidence):
    manifest = read_json(LIVE_MANIFEST)
    assert manifest['status'] == 'PASS_P13_LIVE_DELIVERY'
    assert manifest['evidence_sha256'] == sha256(LIVE / 'evidence.json')
    assert 'reports/p13/live/delivery_manifest.json' not in manifest['artifacts']
    required = {
        'figures/p13/live/MCU_Runtime_Live.pdf',
        'figures/p13/live/MCU_Memory_Live.pdf',
        'reports/P13_Live_STM32_Validation.md',
        'reports/p13/stm32_device_replay.json',
        'scripts/benchmark_p13_device.py',
        'scripts/build_p13_live_report.py',
        'scripts/verify_p13_live.py',
        'results/p13/firmware_build/firmware.bin',
        'results/p13/firmware_build/firmware.elf',
        'results/p13/hardware_preflight/flash-before.bin',
        'results/p13/hardware_validation/flash-after-p13.bin',
        'results/p13/hardware_validation/device_p13_responses.csv',
    }
    assert required <= set(manifest['artifacts'])
    for relative, digest in manifest['artifacts'].items():
        verify_file(ROOT / relative, digest)
    assert evidence['energy'] == 'NOT_MEASURED'
    assert evidence['end_to_end_sensor'] == 'END_TO_END_SENSOR_TEST_PENDING'
    assert evidence['independent_final_cohort'] == 'DATA_COLLECTION_PENDING'
    return len(manifest['artifacts'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--output', type=Path,
        default=ROOT / 'reports/p13_live_verify.json',
    )
    args = parser.parse_args()
    evidence = read_json(LIVE / 'evidence.json')
    assert evidence['status'] == 'PASS_P13_PHYSICAL_DEVICE'
    assert evidence['hardware']['board'] == 'STM32F103C8T6'
    assert evidence['hardware']['probe_serial'] == '6D656D6F7279'
    assert evidence['hardware']['device_id'] == '0x20036410'
    assert evidence['hardware']['clock_hz'] == 72_000_000

    verify_old_p13_manifest()
    goldens = verify_goldens(evidence)
    replay = verify_replay(evidence)
    verify_figures()
    manifest_artifacts = verify_live_manifest(evidence)
    result = {
        'status': 'PASS_P13_LIVE_VERIFIED',
        'goldens': goldens,
        'device_calls': replay['completed_measurements'],
        'mismatches': len(replay['mismatches']),
        'clock_hz': replay['clock_hz'],
        'stack_high_water_bytes': replay['stack_high_water_bytes']['max'],
        'firmware_bin_sha256': sha256(FIRMWARE_BIN),
        'raw_replay_sha256': sha256(RAW_REPLAY),
        'live_manifest_artifacts': manifest_artifacts,
        'old_p13_manifest_sha256': sha256(OLD_P13_MANIFEST),
        'energy': 'NOT_MEASURED',
        'independent_final_cohort': 'DATA_COLLECTION_PENDING',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
