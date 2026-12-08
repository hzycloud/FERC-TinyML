"""Run P14-D golden parity and acquisition smoke; always restore original Flash."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import struct
import subprocess
import sys

from ina226_probe import openocd_base, tcl_path
from p14_protocol import (MODES, MAILBOX_BYTES, fnv1a, decision_bytes, decode_capture, validate_armed)
from verify_p7 import digest

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT/'firmware/stm32f103'
P13_BIN = ROOT/'results/p13/firmware_build/firmware.bin'
P13_SHA = '3d1a2b7f2bdb571e8d03dd8951c101e67c426bf6762484bd02dba543849aab76'


def measurement_command(address, raw):
    return (f'init; poll; wait_halt 2000; mww {address+12:#x} 1; '
            f'poll off; resume; sleep 6500; poll on; halt; '
            f'dump_image {tcl_path(raw)} {address:#x} {MAILBOX_BYTES}; shutdown')


def recover_flash(run, base, before, after, programmed):
    result = dict(recovery_errors=[],original_backup=str(before))
    errors, verified = result['recovery_errors'], False
    if programmed:
        try:
            if not before.exists() or before.stat().st_size != 65536:
                raise ValueError('Original Flash backup unavailable for recovery')
            # No reset/run: keep the core halted until full-image readback passes.
            run([*base,'-c',f'program {tcl_path(before)} 0x08000000 verify exit'],
                'restore-original-flash')
        except BaseException as error:
            errors.append(f'restore: {type(error).__name__}: {error}')
    try:
        run([*base,'-c',f'init; reset halt; dump_image {tcl_path(after)} '
             f'0x08000000 65536; shutdown'],'verify-restored-flash')
        if not before.exists() or before.read_bytes() != after.read_bytes():
            raise ValueError('Full 64 KiB restored Flash differs')
        verified = True
        result.update(restored_flash_sha256=digest(after),original_flash_sha256=digest(before),
                      flash_restored_byte_exact=True)
    except BaseException as error:
        errors.append(f'readback: {type(error).__name__}: {error}')
    action = 'run' if verified or not programmed else 'halt'
    try:
        run([*base,'-c',f'init; reset {action}; shutdown'],'recovery-reset-'+action)
        result['recovery_action'] = 'ORIGINAL_FIRMWARE_RUNNING' if action=='run' else 'TARGET_HALTED_RESTORE_REQUIRED'
    except BaseException as error:
        errors.append(f'reset: {type(error).__name__}: {error}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True,
                        help='explicitly program the separate measurement image and restore P13')
    parser.add_argument('--build-report', type=Path, default=ROOT/'reports/p14/energy_build.json')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/p14/energy_smoke.json')
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    work = ROOT/'results/p14'/f'device-smoke-{stamp}'
    work.mkdir(parents=True,exist_ok=False)
    report = dict(status='P14D_SMOKE_STARTED',source_commit=subprocess.check_output(
        ['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(
            ['git','-C',str(ROOT),'status','--porcelain'],text=True).strip()),
        execution_command=[sys.executable,*sys.argv],commands=[],captures=[],
        energy='ABSOLUTE_ENERGY_NOT_ESTABLISHED',matched_energy_study='NOT_RUN',
        seed=None,physical_wiring='USER_CONFIRMED_SINGLE_SUPPLY',
        voltage_reference='NOT_TRACEABLY_CALIBRATED')
    touched, programmed, code = False, False, 1
    before, after = work/'flash-before.bin', work/'flash-restored.bin'
    base = None

    def run(command,label,timeout=40):
        log = work/(label+'.log')
        entry = dict(command=list(map(str,command)),log=str(log),exit_code=None)
        report['commands'].append(entry)
        try:
            with log.open('wb') as stream:
                result = subprocess.run(command,cwd=ROOT,stdout=stream,
                                        stderr=subprocess.STDOUT,timeout=timeout)
            entry['exit_code'] = result.returncode
        finally:
            if log.exists(): entry['sha256'] = digest(log)
        if result.returncode:
            raise RuntimeError(f'{label}: {log.read_text(errors="replace")}')

    try:
        config_path = ROOT/'configs/p14_energy.yaml'
        config = json.loads(config_path.read_text())
        if (config['epsilon'] != .1 or config['delta'] != .05
            or config['modes'] != list(MODES) or config['smoke_target_ms'] != 1875
            or config['ina226_config'] != 0x4127 or config['golden_inputs'] != 4):
            raise ValueError('P14-D contract changed')
        build = json.loads(args.build_report.read_text())
        if build['status'] != 'PASS_P14D_SOFTWARE_BUILD':
            raise ValueError('Build must pass before hardware use')
        for group in ('input_sha256','artifacts'):
            for path, expected in build[group].items():
                if digest(path) != expected: raise ValueError(f'Build artifact changed: {path}')
        if digest(P13_BIN) != P13_SHA:
            raise ValueError('Frozen P13 restoration image changed')
        address = build['mailbox_address']
        if not 0x20000000 <= address < address+MAILBOX_BYTES <= 0x20004800:
            raise ValueError('Unsafe mailbox range')
        report['build_report_sha256'] = digest(args.build_report)
        report['config_sha256'] = digest(config_path)
        report['firmware_sha256'] = digest(build['firmware_bin'])
        report['frozen_p13_sha256'] = digest(P13_BIN)
        sys.path.insert(0,str(ROOT/'src'))
        from ferc_tinyml.stm32_protocol import parse_c_array
        text = (FW/'generated/golden_data.c').read_text()
        inputs = parse_c_array(text,'ferc_golden_inputs').astype('uint8').tobytes()
        if len(inputs) != 4*1152: raise ValueError('Expected four frozen golden inputs')
        source = work/'golden-inputs.bin'
        source.write_bytes(inputs)
        expected_path = work/'host-decisions.csv'
        run([build['host_reference'],str(source),str(expected_path),'4'],'host-reference')
        with expected_path.open(newline='') as stream:
            expected = {(int(r['row']),r['mode']):{k:int(v) for k,v in r.items()
                if k not in ('row','mode')} for r in csv.DictReader(stream)}
        if len(expected) != 20 or any(r['status'] for r in expected.values()):
            raise ValueError('Host-C golden reference incomplete')
        heads = [parse_c_array(text,f'ferc_golden_head{i}').astype('uint8').reshape(4,6)
                 for i in range(3)]
        base = [part.replace('-work-area-size 0','-work-area-size 4096')
                for part in openocd_base(report)]
        touched = True
        run([*base,'-c',f'init; reset halt; echo [format {{P14_DEV_ID=0x%08x}} '
             f'[mrw 0xE0042000]]; dump_image {tcl_path(before)} 0x08000000 65536; shutdown'],
             'backup-original-flash')
        if before.stat().st_size != 65536 or before.read_bytes()[:P13_BIN.stat().st_size] != P13_BIN.read_bytes():
            raise ValueError('Connected board does not contain frozen P13 image')
        if 'P14_DEV_ID=0x20036410' not in (work/'backup-original-flash.log').read_text(errors='replace'):
            raise ValueError('Unexpected MCU device identity')
        programmed = True
        run([*base,'-c',f'program {tcl_path(Path(build["firmware_elf"]))} verify reset exit'],
            'program-measurement-image')

        def capture(mode,target_ms,tag):
            params = work/(tag+'-params.bin')
            params.write_bytes(struct.pack('<4I',mode,4,target_ms,fnv1a(inputs)))
            readback = work/(tag+'-input-readback.bin')
            armed = work/(tag+'-armed-header.bin')
            command = (f'init; halt; mww {address+12:#x} 0; '
                       f'load_image {tcl_path(source)} {address+128:#x}; '
                       f'load_image {tcl_path(params)} {address+16:#x}; '
                       f'mww {address+8:#x} 0; dump_image {tcl_path(readback)} '
                       f'{address+128:#x} {len(inputs)}; '
                       f'dump_image {tcl_path(armed)} {address:#x} 32; shutdown')
            run([*base,'-c',command],tag+'-upload')
            if readback.read_bytes() != inputs: raise ValueError('Input SWD readback mismatch')
            validate_armed(armed.read_bytes(),mode,4,target_ms,fnv1a(inputs))
            raw = work/(tag+'-capture.bin')
            command = measurement_command(address,raw)
            run([*base,'-c',command],tag+'-run')
            blob = raw.read_bytes()
            result = decode_capture(blob)
            if (result['mode'] != mode or result['target_ms'] != target_ms
                or result['input_count'] != 4 or result['input_fnv'] != fnv1a(inputs)
                or result['expected_input_fnv'] != fnv1a(inputs)
                or blob[128:128+len(inputs)] != inputs):
                raise ValueError('Response does not match the submitted request')
            fnv = 2166136261
            refs = [expected[(i,MODES[mode])] for i in range(4)]
            for _ in range(result['rounds']):
                for ref in refs: fnv = fnv1a(decision_bytes(ref),fnv)
            if fnv != result['decision_fnv']: raise ValueError('Repeated-decision checksum mismatch')
            for i, actual in enumerate(result['first_results']):
                for field in ('exit_index','prediction','accepted','score_calls',
                              'terminal_score_q15','backbone_macs'):
                    if actual[field] != refs[i][field]: raise ValueError(f'Decision mismatch {tag}/{i}/{field}')
                if actual['evidence'] != heads[actual['exit_index']][i].tolist():
                    raise ValueError(f'Evidence mismatch {tag}/{i}')
            if result['accepted'] != result['rounds']*sum(r['accepted'] for r in refs):
                raise ValueError('Accepted count mismatch')
            for index in range(3):
                if result[f'exit{index}'] != result['rounds']*sum(r['exit_index']==index for r in refs):
                    raise ValueError('Exit-use count mismatch')
            report['captures'].append(dict(tag=tag,mode_name=MODES[mode],raw=str(raw),
                raw_sha256=digest(raw),decision_parity='PASS',**result))
            print(f'{tag}: calls={result["calls"]} samples={result["sample_count"]} parity=PASS',flush=True)

        for mode in range(5): capture(mode,0,'golden-'+MODES[mode])
        report['golden_decisions_verified'] = 20
        for mode in range(5): capture(mode,1875,'smoke-'+MODES[mode])
        report['status'] = 'PASS_P14D_DEVICE_SMOKE'
        code = 0
    except BaseException as error:
        report.update(status='FAIL_P14D_DEVICE_SMOKE',error=f'{type(error).__name__}: {error}')
        code = 130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        recovery_errors = []
        if touched:
            recovery = recover_flash(run,base,before,after,programmed)
            report.update(recovery)
            recovery_errors = recovery['recovery_errors']
        if recovery_errors:
            report.update(status='FAIL_P14D_RECOVERY',recovery_errors=recovery_errors)
            code = 1
        report['exit_code'] = code
        report['input_sha256'] = {str(p):digest(p) for p in (
            Path(__file__),ROOT/'scripts/p14_protocol.py',ROOT/'scripts/ina226_probe.py',
            ROOT/'configs/p14_energy.yaml',FW/'generated/golden_data.c')}
        report['artifacts'] = {str(p):digest(p) for p in work.iterdir() if p.is_file()}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        contents = json.dumps(report,indent=2)+'\n'
        (work/'report.json').write_text(contents,encoding='utf-8',newline='\n')
        args.output.write_text(contents,encoding='utf-8',newline='\n')
        print(json.dumps({k:report.get(k) for k in ('status','error','exit_code',
              'golden_decisions_verified','flash_restored_byte_exact','recovery_errors')},indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
