"""Build independent timing modes without overwriting historical device evidence."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from verify_p7 import (FLASH_LIMIT, SRAM_LIMIT, STACK_RESERVE,
                       c_code_without_comments, digest, elf_metadata, text_digest)

ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / 'firmware/stm32f103'


def verify_generated_artifacts(directory):
    directory = Path(directory)
    model = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if model['stage'] != 'Q15_COMPLETE_POLICY_EXPORT':
        raise ValueError('Expected frozen complete Q15 policy export')
    for name, expected in model['artifacts'].items():
        path = directory / name
        actual = text_digest(path) if path.suffix in {'.c', '.h', '.json', '.md'} else digest(path)
        if actual != expected:
            raise ValueError(f'Generated artifact changed: {name}')
    return model


def verify_selected_build(report_path, root=ROOT):
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    if report['status'] != 'PASS_SELECTED_SOFTWARE_BUILD':
        raise ValueError('Selected software build has not passed')
    for group in ('input_sha256', 'artifacts'):
        for name, expected in report[group].items():
            if digest(Path(root) / name) != expected:
                raise ValueError(f'Selected build source/artifact changed: {name}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'reports/stm32_selected_build.json')
    args = parser.parse_args()
    build = FIRMWARE / 'build/selected'
    build.mkdir(parents=True, exist_ok=True)
    commands = []

    def run(*command):
        commands.append(list(map(str, command)))
        result = subprocess.run(command, cwd=FIRMWARE, check=False,
                                text=True, capture_output=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
        if result.stdout:
            print(result.stdout.strip())
        return result.stdout.strip()

    def git(*command):
        return subprocess.check_output(['git', '-C', str(ROOT), *command],
                                       text=True).strip()

    zig = [sys.executable, '-m', 'ziglang']
    toolchain = run(*zig, 'version')
    common = ['-target', 'thumb-freestanding-eabi', '-mcpu=cortex_m3',
              '-mfloat-abi=soft', '-ffreestanding', '-fno-builtin', '-Os',
              '-fno-exceptions', '-fno-unwind-tables',
              '-fno-asynchronous-unwind-tables', '-Wall', '-Wextra', '-Werror',
              '-ffunction-sections', '-fdata-sections', '-Iinclude', '-Igenerated']
    sources = ['src/startup.c', 'src/mcu_main.c', 'src/ferc_engine.c',
               'src/ferc_policy.c', 'src/uart.c',
               'generated/model_data.c', 'generated/policy_data.c']
    model = verify_generated_artifacts(FIRMWARE / 'generated')
    forbidden = re.compile(r'\b(float|double|malloc|calloc|realloc|free|printf|puts)\b')
    for name in sources:
        if forbidden.search(c_code_without_comments(FIRMWARE / name)):
            raise ValueError(f'Forbidden MCU arithmetic/allocation: {name}')
    for test in ('host_test', 'host_selected_test'):
        executable = build / f'{test}.exe'
        run(*zig, 'cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
            '-Iinclude', '-Igenerated', 'src/ferc_engine.c', 'src/ferc_policy.c',
            'generated/model_data.c', 'generated/policy_data.c',
            'generated/golden_data.c', f'tests/{test}.c', '-o', str(executable))
        run(str(executable))
    objects = []
    for source in sources:
        obj = build / (Path(source).stem + '.o')
        run(*zig, 'cc', *common, '-c', source, '-o', str(obj))
        objects.append(str(obj))
    elf_path, bin_path = build / 'firmware.elf', build / 'firmware.bin'
    run(*zig, 'ld.lld', f'--Map={build / "firmware.map"}', '-T', 'linker.ld',
        '--gc-sections', '-o', str(elf_path), *objects)
    run(*zig, 'objcopy', '-O', 'binary', str(elf_path), str(bin_path))
    elf = elf_metadata(elf_path)
    if elf['undefined_symbols'] or not elf['flags'] & 0x200:
        raise ValueError('Invalid firmware linkage or soft-float ABI')
    sizes = {name: section['size'] for name, section in elf['sections'].items()}
    flash = sum(sizes.get(n, 0) for n in ('.isr_vector', '.text', '.data'))
    sram = sizes.get('.data', 0) + sizes.get('.bss', 0)
    if not 0 < flash == bin_path.stat().st_size <= FLASH_LIMIT:
        raise ValueError('Flash limit/image layout failed')
    if sram + STACK_RESERVE > SRAM_LIMIT:
        raise ValueError('Static SRAM + stack reserve exceeds budget')
    inputs = [FIRMWARE / s for s in sources]
    inputs += list((FIRMWARE / 'include').glob('*.h'))
    inputs += list((FIRMWARE / 'generated').glob('*.h'))
    inputs += [FIRMWARE / 'linker.ld', Path(__file__), ROOT / 'scripts/verify_p7.py']
    inputs += [FIRMWARE / f'tests/{test}.c' for test in ('host_test', 'host_selected_test')]
    report = dict(
        status='PASS_SELECTED_SOFTWARE_BUILD', source_commit=git('rev-parse', 'HEAD'),
        working_tree_dirty=bool(git('status', '--porcelain')),
        toolchain=f'Zig {toolchain}', target='STM32F103C8T6 Cortex-M3 soft-float',
        flags=common, commands=commands, exit_code=0,
        flash_bytes=flash, static_sram_bytes=sram, reserved_stack_bytes=STACK_RESERVE,
        flash_limit_bytes=FLASH_LIMIT, sram_limit_bytes=SRAM_LIMIT,
        modes=['B0', 'B1', 'B2', 'P', 'full'],
        host_checks='legacy 4 golden; selected 4 golden + 32 stress, all five modes',
        generated_manifest_sha256=digest(FIRMWARE / 'generated/manifest.json'),
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in inputs},
        artifacts={str(p.relative_to(ROOT)): digest(p)
                   for p in (elf_path, bin_path, build / 'firmware.map')},
        historical_image_sha256=digest(FIRMWARE / 'prebuilt/ferc-complete-motionsense-s42.bin'),
        hardware_status='NOT_PROGRAMMED', stack_high_water='NOT_MEASURED',
        matched_latency='NOT_MEASURED', energy='NOT_MEASURED',
        timing_scope='One selected policy call, including router/gate/result construction; '
                     'excludes UART and host preprocessing. V1 shared trace is diagnostic.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: report[k] for k in ('status', 'flash_bytes',
                     'static_sram_bytes', 'hardware_status')}, indent=2))


if __name__ == '__main__':
    main()
