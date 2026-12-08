"""Verify the software-only P7 firmware export and Cortex-M3 link."""
import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / 'firmware' / 'stm32f103' / 'generated'
FLASH_LIMIT = 64 * 1024
SRAM_LIMIT = 20 * 1024
STACK_RESERVE = 2 * 1024


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(path):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def command(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def _c_string(blob, offset):
    end = blob.find(b'\0', offset)
    assert end >= offset
    return blob[offset:end].decode('ascii')


def elf_metadata(path):
    data = Path(path).read_bytes()
    assert data[:4] == b'\x7fELF'
    assert data[4] == 1, 'expected ELF32'
    assert data[5] == 1, 'expected little-endian ELF'
    header = struct.unpack_from('<16sHHIIIIIHHHHHH', data, 0)
    (_, _, machine, _, entry, _, section_offset, flags, _, _, _,
     section_entry_size, section_count, section_name_index) = header
    assert machine == 40, 'expected EM_ARM'
    assert section_entry_size == 40
    section_headers = []
    for index in range(section_count):
        values = struct.unpack_from(
            '<IIIIIIIIII', data, section_offset + index * section_entry_size)
        section_headers.append({
            'name_offset': values[0],
            'type': values[1],
            'flags': values[2],
            'address': values[3],
            'offset': values[4],
            'size': values[5],
            'link': values[6],
            'entry_size': values[9],
        })
    names_header = section_headers[section_name_index]
    names = data[names_header['offset']:
                 names_header['offset'] + names_header['size']]
    sections = {}
    for section in section_headers:
        section['name'] = _c_string(names, section['name_offset'])
        sections[section['name']] = section
    undefined = []
    for section in section_headers:
        if section['type'] != 2:  # SHT_SYMTAB
            continue
        strings_header = section_headers[section['link']]
        strings = data[strings_header['offset']:
                       strings_header['offset'] + strings_header['size']]
        assert section['entry_size'] == 16
        for offset in range(section['offset'],
                            section['offset'] + section['size'], 16):
            name_offset, _, _, _, _, section_index = struct.unpack_from(
                '<IIIBBH', data, offset)
            if section_index == 0 and name_offset:
                undefined.append(_c_string(strings, name_offset))
    return {
        'machine': machine,
        'entry': entry,
        'flags': flags,
        'sections': sections,
        'undefined_symbols': undefined,
    }


def c_code_without_comments(path):
    source = Path(path).read_text(encoding='utf-8')
    source = re.sub(r'/\*.*?\*/', '', source, flags=re.DOTALL)
    return re.sub(r'//.*$', '', source, flags=re.MULTILINE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--firmware-elf', type=Path, required=True)
    parser.add_argument('--firmware-bin', type=Path, required=True)
    parser.add_argument('--host-test', type=Path)
    parser.add_argument('--run-host', action='store_true')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'reports' / 'p7_acceptance.json')
    args = parser.parse_args()

    model_manifest_path = GENERATED / 'manifest.json'
    model_manifest = json.loads(model_manifest_path.read_text(encoding='utf-8'))
    assert model_manifest['firmware_arithmetic'] == 'integer_only'
    assert model_manifest['float_ops'] == []
    assert model_manifest['golden_prediction_agreement'] == 1.0
    assert model_manifest['max_reference_error'] <= 1
    for name, expected in model_manifest['artifacts'].items():
        actual = (
            text_digest(GENERATED / name)
            if Path(name).suffix in {'.c', '.h', '.json', '.md'}
            else digest(GENERATED / name)
        )
        assert actual == expected, name

    header = (GENERATED / 'model_data.h').read_text(encoding='utf-8')
    counts = [
        int(value) for value in re.findall(
            r'#define FERC_(?:STAGE|HEAD)\d_WEIGHT_COUNT (\d+)', header)
    ]
    assert len(counts) == 6
    assert sum(counts) == model_manifest['tensor_bytes'] == 3208

    audited_sources = {
        ROOT / 'firmware/stm32f103/src/ferc_engine.c',
        ROOT / 'firmware/stm32f103/src/ferc_policy.c',
        ROOT / 'firmware/stm32f103/src/uart.c',
        ROOT / 'firmware/stm32f103/src/mcu_main.c',
        ROOT / 'firmware/stm32f103/src/startup.c',
        ROOT / 'firmware/stm32f103/include/ferc_engine.h',
        ROOT / 'firmware/stm32f103/include/ferc_policy.h',
        ROOT / 'firmware/stm32f103/include/uart.h',
        ROOT / 'firmware/stm32f103/generated/policy_data.c',
        ROOT / 'firmware/stm32f103/generated/policy_data.h',
    }
    forbidden = re.compile(
        r'\b(float|double|malloc|calloc|realloc|free|printf|puts)\b')
    assert not any(forbidden.search(c_code_without_comments(path))
                   for path in audited_sources)

    elf = elf_metadata(args.firmware_elf)
    assert elf['machine'] == 40
    assert elf['flags'] & 0x200, 'expected EF_ARM_ABI_FLOAT_SOFT'
    assert elf['flags'] & 0x05000000 == 0x05000000, 'expected EABI version 5'
    assert elf['undefined_symbols'] == [], elf['undefined_symbols']

    attributes_status = 'NOT_AVAILABLE'
    readelf = shutil.which('readelf')
    if readelf:
        attributes = command(readelf, '-A', str(args.firmware_elf))
        assert 'Tag_CPU_name: "cortex-m3"' in attributes
        assert 'Tag_THUMB_ISA_use: Thumb-2' in attributes
        assert 'Tag_ABI_VFP_args' not in attributes
        attributes_status = 'READELF_VERIFIED'

    size = {name: section['size']
            for name, section in elf['sections'].items()}
    assert '.ARM.exidx' not in size and '.ARM.extab' not in size
    flash_bytes = sum(size.get(name, 0)
                      for name in ('.isr_vector', '.text', '.data'))
    static_sram = size.get('.data', 0) + size.get('.bss', 0)
    assert 0 < flash_bytes <= FLASH_LIMIT
    assert static_sram + STACK_RESERVE <= SRAM_LIMIT
    assert args.firmware_bin.stat().st_size == flash_bytes
    complete_policy = (
        model_manifest.get('stage') == 'Q15_COMPLETE_POLICY_EXPORT')
    prebuilt_name = (
        'ferc-complete-motionsense-s42.bin'
        if complete_policy else 'ferc-p2-uci-s42.bin'
    )
    prebuilt = ROOT / 'firmware' / 'stm32f103' / 'prebuilt' / prebuilt_name
    prebuilt_manifest_path = prebuilt.parent / 'manifest.json'
    prebuilt_manifest = json.loads(
        prebuilt_manifest_path.read_text(encoding='utf-8'))
    if attributes_status == 'NOT_AVAILABLE':
        assert '-mcpu=cortex_m3' in prebuilt_manifest['build_flags']
        assert '-mfloat-abi=soft' in prebuilt_manifest['build_flags']
    assert prebuilt.exists()
    assert prebuilt.read_bytes() == args.firmware_bin.read_bytes()
    assert prebuilt.stat().st_size == flash_bytes
    assert prebuilt_manifest['size_bytes'] == flash_bytes
    assert prebuilt_manifest['sha256'] == digest(prebuilt)
    assert prebuilt_manifest['hardware_status'] == 'NOT_PROGRAMMED'

    if args.run_host:
        assert args.host_test is not None and args.host_test.exists()
        subprocess.run([str(args.host_test.resolve())], check=True)

    official_path = ROOT / 'reports' / 'p7_official_sources_actual.json'
    official = json.loads(official_path.read_text(encoding='utf-8'))
    assert official['cmsis_nn']['license'] == 'Apache-2.0'
    assert official['tflite_micro']['license'] == 'Apache-2.0'

    revision = command('git', '-C', str(ROOT), 'rev-parse', 'HEAD').strip()
    dirty = bool(command('git', '-C', str(ROOT), 'status', '--porcelain').strip())
    acceptance = {
        'status': 'PASS_P7_SOFTWARE_DEPLOYMENT',
        'verification_commit': revision,
        'verification_working_tree_dirty': dirty,
        'source_run': model_manifest['source_run'],
        'source_revision': model_manifest['source_revision'],
        'model_scope': (
            model_manifest.get('scope', 'representative INT8 backbone')
        ),
        'firmware_scope': (
            'complete normalized quantized input, three evidence exits, '
            'Q15 EEFP router, terminal risk, CIC gate and UART/DWT response'
            if complete_policy else
            'normalized quantized input and three evidence exits; '
            'EEFP router, CIC decision and raw sensor preprocessing excluded'
        ),
        'complete_policy': complete_policy,
        'policy_artifact_hashes': {
            name: model_manifest['artifacts'][name]
            for name in ('policy_data.h', 'policy_data.c',
                         'fixed_policy.json', 'fixed_test_metrics.json')
        } if complete_policy else {},
        'host_golden_vectors': 4,
        'golden_prediction_agreement': (
            model_manifest['golden_prediction_agreement']
        ),
        'stage_reference_max_error': (
            model_manifest['stage_reference_max_error']
        ),
        'head_reference_max_error': (
            model_manifest['head_reference_max_error']
        ),
        'quantized_weight_payload_bytes': model_manifest['tensor_bytes'],
        'flash_bytes': flash_bytes,
        'flash_limit_bytes': FLASH_LIMIT,
        'static_sram_bytes': static_sram,
        'sram_limit_bytes': SRAM_LIMIT,
        'reserved_stack_bytes': STACK_RESERVE,
        'stack_high_water': 'NOT_MEASURED',
        'elf_machine': 'ARM',
        'elf_abi': 'EABI5 soft-float',
        'target_attributes_status': attributes_status,
        'hardware': {
            'board': 'STM32F103C8T6',
            'connected': False,
            'programmed': 'NOT_MEASURED',
            'golden_vectors_on_device': 'NOT_MEASURED',
            'latency': 'NOT_MEASURED',
            'cycles': 'NOT_MEASURED',
            'energy': 'NOT_MEASURED',
        },
        'hashes': {
            'model_manifest': digest(model_manifest_path),
            'model_data_h': digest(GENERATED / 'model_data.h'),
            'model_data_c': digest(GENERATED / 'model_data.c'),
            'golden_data_h': digest(GENERATED / 'golden_data.h'),
            'golden_data_c': digest(GENERATED / 'golden_data.c'),
            'firmware_elf': digest(args.firmware_elf),
            'firmware_bin': digest(args.firmware_bin),
            'firmware_prebuilt_bin': digest(prebuilt),
            'firmware_prebuilt_manifest': digest(prebuilt_manifest_path),
            'official_source_audit': digest(official_path),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(acceptance, indent=2) + '\n',
                           encoding='utf-8')
    print(json.dumps({
        'status': acceptance['status'],
        'flash_bytes': flash_bytes,
        'static_sram_bytes': static_sram,
        'host_golden_vectors': acceptance['host_golden_vectors'],
        'hardware': acceptance['hardware'],
    }, indent=2))


if __name__ == '__main__':
    main()
