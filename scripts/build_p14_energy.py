"""Build the separate P14-D image; preserve the frozen P13 algorithm sources."""
import argparse
import datetime
import json
from pathlib import Path
import struct
import subprocess
import sys

from build_selected_firmware import verify_generated_artifacts
from verify_p7 import digest, elf_metadata, text_digest

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT/'firmware/stm32f103'
FROZEN_REVISION = '2809cb7'
FROZEN_SOURCES = ('src/ferc_engine.c','src/ferc_policy.c','include/ferc_engine.h',
                  'include/ferc_policy.h','generated/model_data.c',
                  'generated/model_data.h','generated/policy_data.c','generated/policy_data.h')


def symbol_address(path, name):
    blob = Path(path).read_bytes()
    sections = elf_metadata(path)['sections']
    symbols, strings = sections['.symtab'], sections['.strtab']
    for at in range(symbols['offset'], symbols['offset']+symbols['size'], 16):
        offset, address, size, _, _, _ = struct.unpack_from('<IIIBBH', blob, at)
        begin = strings['offset']+offset
        end = blob.find(b'\0', begin)
        if blob[begin:end].decode('ascii') == name:
            return address, size
    raise ValueError(f'Missing ELF symbol {name}')


def verify_frozen_sources():
    import hashlib
    checked = {}
    for name in FROZEN_SOURCES:
        path = FW/name
        historical = subprocess.check_output(['git','-C',str(ROOT),'show',
            f'{FROZEN_REVISION}:firmware/stm32f103/{name}']).replace(b'\r\n',b'\n')
        if text_digest(path) != hashlib.sha256(historical).hexdigest():
            raise ValueError(f'Frozen inference source changed: {name}')
        checked[name] = digest(path)
    verify_generated_artifacts(FW/'generated')
    return checked


def build(output):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT/'results/p14'/f'build-{stamp}'
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(status='P14D_BUILD_STARTED', source_commit=subprocess.check_output(
        ['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(
            ['git','-C',str(ROOT),'status','--porcelain'],text=True).strip()),
        build_directory=str(directory), commands=[], energy='NOT_MEASURED',
        hardware='NOT_PROGRAMMED', seed=None)
    sources = ['src/startup.c','src/energy_main.c','src/energy_protocol.c',
               'src/ferc_engine.c','src/ferc_policy.c','generated/model_data.c',
               'generated/policy_data.c','diagnostics/i2c_probe.c']

    def run(command, label):
        log = directory/(label+'.log')
        entry = dict(command=list(map(str,command)), log=str(log))
        report['commands'].append(entry)
        with log.open('wb') as stream:
            result = subprocess.run(command,cwd=FW,stdout=stream,stderr=subprocess.STDOUT,timeout=60)
        entry.update(exit_code=result.returncode,sha256=digest(log))
        if result.returncode:
            raise RuntimeError(f'{label}: {log.read_text(errors="replace")}')

    code = 1
    try:
        report['frozen_source_sha256'] = verify_frozen_sources()
        zig = [sys.executable,'-m','ziglang']
        report['toolchain'] = subprocess.check_output([*zig,'version'],text=True).strip()
        for name, test_sources in (
            ('host_energy_test',['src/energy_protocol.c','tests/host_energy_test.c']),
            ('host_selected_test',['src/ferc_engine.c','src/ferc_policy.c',
                'generated/model_data.c','generated/policy_data.c',
                'generated/golden_data.c','tests/host_selected_test.c']),
        ):
            exe = directory/(name+'.exe')
            run([*zig,'cc','-std=c11','-O2','-UNDEBUG','-Wall','-Wextra','-Werror',
                 '-Iinclude','-Igenerated',*test_sources,'-o',str(exe)], name+'-build')
            run([str(exe)],name+'-run')
        native = directory/'host_policy_batch.exe'
        run([*zig,'cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-Iinclude','-Igenerated',
             'src/ferc_engine.c','src/ferc_policy.c','generated/model_data.c',
             'generated/policy_data.c','tests/host_policy_batch.c','-o',str(native)],'host-reference-build')
        flags = ['-target','thumb-freestanding-eabi','-mcpu=cortex_m3','-mfloat-abi=soft',
                 '-ffreestanding','-fno-builtin','-Os','-fno-exceptions','-fno-unwind-tables',
                 '-fno-asynchronous-unwind-tables','-Wall','-Wextra','-Werror',
                 '-ffunction-sections','-fdata-sections','-Iinclude','-Igenerated','-Idiagnostics']
        objects = []
        for source in sources:
            obj = directory/(Path(source).stem+'.o')
            run([*zig,'cc',*flags,'-c',source,'-o',str(obj)],'compile-'+Path(source).stem)
            objects.append(str(obj))
        elf, binary, map_file = (directory/name for name in ('energy.elf','energy.bin','energy.map'))
        run([*zig,'ld.lld','-T','linker.ld','--gc-sections',f'--Map={map_file}',
             '-o',str(elf),*objects],'arm-link')
        run([*zig,'objcopy','-O','binary',str(elf),str(binary)],'arm-objcopy')
        metadata = elf_metadata(elf)
        sizes = {k:v['size'] for k,v in metadata['sections'].items()}
        flash = sum(sizes.get(k,0) for k in ('.isr_vector','.text','.data'))
        sram = sizes.get('.data',0)+sizes.get('.bss',0)
        address, mailbox_bytes = symbol_address(elf,'p14_box')
        if (metadata['undefined_symbols'] or not metadata['flags'] & 0x200
            or not 0 < flash == binary.stat().st_size <= 65536
            or sram+2048>20480 or mailbox_bytes!=11584
            or not 0x20000000 <= address < address+mailbox_bytes <= 0x20004800):
            raise ValueError('P14 firmware linkage, mailbox layout or memory budget failed')
        report.update(status='PASS_P14D_SOFTWARE_BUILD',firmware_elf=str(elf),firmware_bin=str(binary),
            host_reference=str(native),mailbox_address=address,mailbox_bytes=mailbox_bytes,
            flash_bytes=flash,static_sram_bytes=sram,reserved_stack_bytes=2048,
            flags=flags,undefined_symbols=metadata['undefined_symbols'])
        code = 0
    except Exception as error:
        report.update(status='FAIL_P14D_BUILD',error=f'{type(error).__name__}: {error}')
    finally:
        inputs = [FW/p for p in sources]+list((FW/'include').glob('*.h'))
        inputs += list((FW/'generated').glob('*.h'))+[FW/'diagnostics/i2c_probe.h',FW/'linker.ld',
                  Path(__file__),ROOT/'scripts/p14_protocol.py',ROOT/'configs/p14_energy.yaml']
        report['input_sha256'] = {str(p):digest(p) for p in inputs}
        report['artifacts'] = {str(p):digest(p) for p in directory.iterdir() if p.is_file()}
        report['exit_code'] = code
        output.parent.mkdir(parents=True,exist_ok=True)
        contents = json.dumps(report,indent=2)+'\n'
        (directory/'report.json').write_text(contents,encoding='utf-8',newline='\n')
        output.write_text(contents,encoding='utf-8',newline='\n')
        print(json.dumps({k:report.get(k) for k in ('status','error','flash_bytes','static_sram_bytes')},indent=2))
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/p14/energy_build.json')
    raise SystemExit(build(parser.parse_args().output))
