"""Additive P15 build, development component profiling and immutable MCU replay."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from ina226_probe import openocd_base, tcl_path as _tcl_path
from build_p14_energy import symbol_address, verify_frozen_sources
from verify_p7 import elf_metadata

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / 'firmware/stm32f103'
OUT = ROOT / 'results/p15'
INPUT_OFFSET, PROFILE_OFFSET, RESULT_OFFSET, MAILBOX_BYTES = 584, 9800, 11912, 13832
COMPONENTS = ['convolution','pool','head','base_decision','features','old_correction','new_linear','terminal_risk','accept_gate']


def tcl_path(value):
    return _tcl_path(Path(value))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def verify_protocol():
    seal = json.loads((ROOT/'reports/p15/protocol_seal.json').read_text())
    for name,key in [('docs/P15_PreRegistered_Protocol.md','protocol_sha256'),('configs/p15_final.json','config_sha256')]:
        if sha(ROOT/name) != seal[key]:
            raise ValueError('Frozen P15 protocol/config changed: '+name)
    if (OUT/'final_freeze.json').exists():
        raise ValueError('P15 is closed; no new optimization or profiling')
    return seal


def decode_header(data):
    if len(data) != 64:
        raise ValueError('P15 header must contain 64 bytes')
    values = struct.unpack('<16I', data)
    if values[:4] != (0x50313542,1,2,0) or not 1 <= values[4] <= 8 or values[5] or values[6] != 72000000 or not 0 < values[7] <= 2048:
        raise ValueError('P15 identity/state/clock/stack/error invalid')
    return dict(count=values[4], clock_hz=values[6], stack=values[7], timer_overhead=values[8])


def logged(command, directory, label, report, *, cwd=ROOT, timeout=90):
    path = directory/(label+'.log')
    entry=dict(command=list(map(str,command)),exit_code=None,log=str(path))
    report.setdefault('commands',[]).append(entry)
    try:
        with path.open('wb') as stream:
            completed = subprocess.run(list(map(str,command)), cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        entry.update(status='TIMEOUT',log_sha256=sha(path)); raise
    entry.update(exit_code=completed.returncode,log_sha256=sha(path))
    if completed.returncode:
        raise RuntimeError(label+': '+path.read_text(errors='replace')[-3000:])
    return path


def build():
    verify_protocol(); verify_frozen_sources()
    history_path=OUT/'history_before.json'
    if not history_path.exists():
        names=subprocess.check_output(['git','ls-tree','-r','--name-only','cf5516c'],cwd=ROOT,text=True).splitlines()
        history={name:sha(ROOT/name) for name in names if name not in ('AGENTS.md','reports/progress.md')}
        write(history_path,dict(base='cf5516c',sha256=history))
    directory = OUT/('build-'+stamp()); directory.mkdir(parents=True)
    report = dict(status='BUILD_STARTED', directory=str(directory), source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(), commands=[])
    zig = [sys.executable,'-m','ziglang']
    sources = ['p15/p15_policy.c','generated/model_data.c','generated/policy_data.c']
    logged([*zig,'cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-Iinclude','-Igenerated','-Ip15',*sources,'p15/p15_host.c','-o',directory/'host.exe'],directory,'host-build',report,cwd=FW)
    flags = ['-target','thumb-freestanding-eabi','-mcpu=cortex_m3','-mfloat-abi=soft','-ffreestanding','-fno-builtin','-Os','-fno-exceptions','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections','-Iinclude','-Igenerated','-Ip15']
    objects=[]
    for name in ['src/startup.c','p15/p15_main.c',*sources]:
        obj=directory/(Path(name).stem+'.o'); objects.append(obj)
        logged([*zig,'cc',*flags,'-c',name,'-o',obj],directory,'compile-'+Path(name).stem,report,cwd=FW)
    elf=directory/'p15.elf'; binary=directory/'p15.bin'
    logged([*zig,'ld.lld','-T','linker.ld','--gc-sections',f'--Map={directory / "p15.map"}','-o',elf,*objects],directory,'link',report,cwd=FW)
    logged([*zig,'objcopy','-O','binary',elf,binary],directory,'objcopy',report,cwd=FW)
    meta=elf_metadata(elf); sizes={k:v['size'] for k,v in meta['sections'].items()}
    flash=sum(sizes.get(k,0) for k in ('.isr_vector','.text','.data')); ram=sizes.get('.data',0)+sizes.get('.bss',0)
    address, size=symbol_address(elf,'p15_box')
    if flash>65536 or ram+2048>20480 or size!=MAILBOX_BYTES or meta['undefined_symbols']:
        raise ValueError(f'P15 resource/ABI failure: {flash=} {ram=} {size=}')
    report.update(status='PASS_BUILD',elf=str(elf),binary=str(binary),host=str(directory/'host.exe'),mailbox_address=address,mailbox_bytes=size,flash_bytes=flash,static_sram_bytes=ram,reserved_stack_bytes=2048,flags=flags)
    report['source_sha256']={str(FW/p):sha(FW/p) for p in ['p15/p15_policy.c','p15/p15_main.c','p15/p15_host.c','p15/p15.h',*sources]}
    report['artifacts']={str(p):sha(p) for p in directory.iterdir() if p.is_file()}
    write(directory/'report.json',report); write(OUT/'build.json',report)
    print(json.dumps({k:report[k] for k in ['status','flash_bytes','static_sram_bytes','mailbox_address','mailbox_bytes']}))
    return report


def development_inputs():
    from run_p10 import source_context
    source, manifest, arrays, model, costs, frozen, thresholds, routes, candidates, native, risk = source_context('motionsense',42)
    config=json.loads((ROOT/'configs/p15_final.json').read_text())
    key=str((source/'manifest.json').relative_to(ROOT)).replace('\\','/')
    if sha(source/'manifest.json')!=config['source_manifest_sha256'][key]:
        raise ValueError('Registered development source manifest changed')
    mask=np.isin(arrays['subject'],frozen['roles']['router_fit'])
    indices=np.flatnonzero(mask)[:32]
    q=json.loads((ROOT/'results/m5-motionsense-five-seed-p2-s42/export/quantization.json').read_text())
    x=((arrays['x'][indices]-arrays['mean'])/arrays['scale']).astype(np.float32)
    inputs=np.clip(np.rint(x/q['input_scale']+q['input_zero_point']),0,255).astype(np.uint8)
    return inputs.reshape(len(inputs),-1),arrays['ids'][indices].astype(str).tolist()


def verify_host():
    from ferc_tinyml.fixed_policy import build_online_features_q15, terminal_logits_q15
    report=json.loads((OUT/'build.json').read_text()); directory=OUT/('host-check-'+stamp()); directory.mkdir(parents=True)
    inputs,ids=development_inputs(); inp=directory/'inputs.u8'; inp.write_bytes(inputs.tobytes())
    trace_file=directory/'trace.bin'; result_file=directory/'decisions.bin'; old_csv=directory/'old.csv'
    old=json.loads((ROOT/'reports/p14/energy_build_final.json').read_text())
    old_exe=Path(old['host_reference'])
    if sha(old_exe)!=old['artifacts'][str(old_exe)]: raise ValueError('Frozen reference executable changed')
    commands={}
    logged([report['host'],'trace',inp,trace_file,len(inputs)],directory,'trace',commands)
    logged([report['host'],'replay',inp,result_file,len(inputs)],directory,'replay',commands)
    logged([old_exe,inp,old_csv,len(inputs)],directory,'old-reference',commands)
    data=trace_file.read_bytes(); decisions=result_file.read_bytes()
    ev=np.array([np.frombuffer(data,dtype=np.uint8,count=18,offset=i*264+108).reshape(3,6) for i in range(len(inputs))]).transpose(1,0,2)
    fixed=json.loads((FW/'generated/fixed_policy.json').read_text())
    py=build_online_features_q15(ev,fixed['qhats_q15'],fixed['costs_macs'],fixed['per_sample_budget_macs'],fixed['evidence_scales_q15'])
    for i in range(len(inputs)):
        raw=np.frombuffer(data,dtype='<i4',count=27,offset=i*264+132).reshape(3,9)
        if not np.array_equal(raw,py['features'][:,i]): raise ValueError('Native/Python feature mismatch')
    modes=['B0','B1','B2','P','full']
    with old_csv.open(newline='') as stream:
        for row in csv.DictReader(stream):
            i,m=int(row['row']),modes.index(row['mode'])
            fields=struct.unpack_from('<4BiI',decisions,(i*10+m)*24)
            expected=tuple(int(row[k]) for k in ['exit_index','prediction','accepted','score_calls','terminal_score_q15','backbone_macs'])
            if fields!=expected: raise ValueError('Native frozen-baseline mismatch')
    commands.update(status='PASS_HOST_PARITY',cases=len(inputs),baseline_decisions=len(inputs)*5,feature_values=len(inputs)*27,input_ids=ids,
                    build_report_sha256=sha(OUT/'build.json'),input_sha256=sha(inp),config_sha256=sha(ROOT/'configs/p15_final.json'))
    write(directory/'report.json',commands); write(OUT/'host_check.json',commands)
    print(json.dumps({k:commands[k] for k in ['status','cases','baseline_decisions','feature_values']}))


def decoded_profile(data, count):
    rows=[]
    for i in range(count):
        cycles=np.frombuffer(data,dtype='<u4',count=27,offset=PROFILE_OFFSET+i*264).reshape(3,9)
        rows.append(cycles.tolist())
    return rows


def resume_captures(directory, inputs, parameters):
    """Recover only the complete, host-checked prefix after external interruption."""
    directory=Path(directory)
    progress=json.loads((directory/'progress.json').read_text())
    if (directory/'parameters.bin').read_bytes()!=parameters:
        raise ValueError('Resume parameters changed')
    rows=[]
    for index in range(progress['captures']):
        chunk=inputs[index*8:index*8+8]
        inp=directory/f'input-{index:04d}.bin'
        capture=directory/f'capture-{index:04d}.bin'
        if inp.read_bytes()!=chunk.tobytes() or (directory/f'readback-{index:04d}.bin').read_bytes()!=inp.read_bytes():
            raise ValueError('Resume input mismatch')
        if (directory/f'params-readback-{index:04d}.bin').read_bytes()!=parameters:
            raise ValueError('Resume parameter readback mismatch')
        data=capture.read_bytes(); header=decode_header(data[:64])
        native=(directory/f'host-results-{index:04d}.bin').read_bytes()
        if len(data)!=MAILBOX_BYTES or len(native)!=len(chunk)*10*24 or header['count']!=len(chunk):
            raise ValueError('Resume capture length/count mismatch')
        for i in range(len(chunk)*10):
            actual=data[RESULT_OFFSET+i*24:RESULT_OFFSET+(i+1)*24]; expected=native[i*24:(i+1)*24]
            if actual[:12]!=expected[:12] or actual[16:22]!=expected[16:22]:
                raise ValueError('Resume complete decision mismatch')
        rows.append(dict(index=index,kind='replay',repetition=0,input_sha256=sha(inp),capture=str(capture.resolve()),capture_sha256=sha(capture),resumed_from=str(directory.resolve()),**header))
    return rows


def device(stage, resume=None):
    verify_protocol()
    if stage=='components' and (OUT/'component_profile.json').exists():
        raise FileExistsError('First successful component profile is immutable')
    if stage=='replay' and (OUT/'replay/latest.json').exists() and json.loads((OUT/'replay/latest.json').read_text())['status']=='PASS_REAL_MCU_REPLAY':
        raise FileExistsError('Successful full replay already exists')
    host_check=json.loads((OUT/'host_check.json').read_text())
    if host_check['status']!='PASS_HOST_PARITY' or host_check.get('build_report_sha256')!=sha(OUT/'build.json') or host_check.get('config_sha256')!=sha(ROOT/'configs/p15_final.json'):
        raise ValueError('Host parity prerequisite missing')
    build_report=json.loads((OUT/'build.json').read_text())
    for path,digest in build_report['artifacts'].items():
        if sha(path)!=digest: raise ValueError('Changed build: '+path)
    directory=OUT/stage/('attempt-'+stamp()); directory.mkdir(parents=True)
    report=dict(status='STARTED',stage=stage,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),runner_sha256=sha(__file__),commands=[],hardware='REAL_DEVICE',captures=[])
    base=[v.replace('-work-area-size 0','-work-area-size 4096') for v in openocd_base(report)]
    backup=directory/'flash-before.bin'; restored=directory/'flash-restored.bin'; programmed=False
    address=build_report['mailbox_address']; code=1
    try:
        if stage=='components':
            inputs,ids=development_inputs(); warmup=inputs[:4]
            blocks=[('warmup',0,warmup)] + [('profile',r,inputs[k:k+8]) for r in range(3) for k in range(0,len(inputs),8)]
            (directory/'input-ids.json').write_text(json.dumps(ids),encoding='utf-8')
            parameters=b'\0'*520
        else:
            deployment=json.loads((OUT/'deployment/freeze.json').read_text())
            seal=json.loads((OUT/'deployment/seal.json').read_text())
            if sha(OUT/'deployment/freeze.json')!=seal['freeze_sha256']:
                raise ValueError('Deployment freeze changed')
            for name,digest in deployment['artifacts'].items():
                if sha(OUT/'deployment'/name)!=digest: raise ValueError('Deployment artifact changed: '+name)
            if deployment['families']!=json.loads((ROOT/'configs/p15_final.json').read_text())['families'] or deployment['selection_sha256']!=sha(OUT/'seed-42/selection.json'):
                raise ValueError('Deployment roster or selection changed')
            inputs=np.fromfile(OUT/'deployment/test-inputs.u8',dtype=np.uint8).reshape(-1,1152)
            parameters=(OUT/'deployment/parameters.bin').read_bytes()
            if len(inputs)!=deployment['test_count'] or len(parameters)!=520: raise ValueError('Deployment length mismatch')
            blocks=[('replay',0,inputs[k:k+8]) for k in range(0,len(inputs),8)]
            if resume:
                report['captures']=resume_captures(resume,inputs,parameters)
                report['resume_directory']=str(Path(resume).resolve())
        pfile=directory/'parameters.bin'; pfile.write_bytes(parameters)
        init=logged([*base,'-c',f'init; reset halt; echo [format {{P15_DEV_ID=0x%08x}} [mrw 0xE0042000]]; dump_image {tcl_path(backup)} 0x08000000 65536; shutdown'],directory,'backup',report)
        if backup.stat().st_size!=65536 or 'P15_DEV_ID=0x20036410' not in init.read_text():
            raise ValueError('Unexpected target or incomplete backup')
        programmed=True
        logged([*base,'-c',f'program {tcl_path(build_report["elf"])} verify reset exit'],directory,'program',report)
        for index,(kind,repetition,chunk) in enumerate(blocks):
            if index<len(report['captures']): continue
            inp=directory/f'input-{index:04d}.bin'; capture=directory/f'capture-{index:04d}.bin'; check=directory/f'readback-{index:04d}.bin'; param_check=directory/f'params-readback-{index:04d}.bin'
            inp.write_bytes(chunk.tobytes()); count=len(chunk)
            host_trace=directory/f'host-trace-{index:04d}.bin'
            host_results=directory/f'host-results-{index:04d}.bin'
            if stage=='components':
                logged([build_report['host'],'trace',inp,host_trace,count],directory,f'host-trace-{index:04d}',report)
            logged([build_report['host'],'replay',inp,host_results,count,pfile],directory,f'host-results-{index:04d}',report)
            cmd=1 if stage=='components' else 2
            wait_ms=4500 if stage=='replay' else 2500
            tcl=f'init; halt; load_image {tcl_path(inp)} {address+INPUT_OFFSET}; load_image {tcl_path(pfile)} {address+64}; dump_image {tcl_path(param_check)} {address+64} 520; dump_image {tcl_path(check)} {address+INPUT_OFFSET} {count*1152}; mww {address+16} {count}; mww {address+8} 0; mww {address+12} {cmd}; poll off; resume; sleep {wait_ms}; poll on; halt; dump_image {tcl_path(capture)} {address} {MAILBOX_BYTES}; shutdown'
            logged([*base,'-c',tcl],directory,f'capture-{index:04d}',report)
            if check.read_bytes()!=inp.read_bytes(): raise ValueError('Input readback mismatch')
            if param_check.read_bytes()!=parameters: raise ValueError('Parameter readback mismatch')
            data=capture.read_bytes(); header=decode_header(data[:64])
            if header['count']!=count: raise ValueError('Capture count mismatch')
            native=host_results.read_bytes()
            for i in range(count):
                if stage=='components':
                    expected_trace=host_trace.read_bytes()[i*264+108:(i+1)*264]
                    if data[PROFILE_OFFSET+i*264+108:PROFILE_OFFSET+(i+1)*264]!=expected_trace:
                        raise ValueError('Device/native trace mismatch')
                for m in range(5 if stage=='components' else 10):
                    at=(i*10+m)*24; actual=data[RESULT_OFFSET+at:RESULT_OFFSET+at+24]; expected=native[at:at+24]
                    if actual[:12]!=expected[:12] or actual[16:22]!=expected[16:22]:
                        raise ValueError('Device/native complete decision mismatch')
            row=dict(index=index,kind=kind,repetition=repetition,input_sha256=sha(inp),capture=str(capture),capture_sha256=sha(capture),**header)
            if stage=='components': row['components']=decoded_profile(data,count)
            report['captures'].append(row)
            write(directory/'checkpoint.json',report)
            write(directory/'progress.json',dict(captures=len(report['captures']),total=len(blocks)))
            if index%20==0: print(json.dumps(dict(stage=stage,captured=index+1,total=len(blocks))),flush=True)
        report['status']='PASS_REAL_MCU_'+stage.upper(); code=0
    except Exception as error:
        report.update(status='FAIL_OR_BLOCKED',error=f'{type(error).__name__}: {error}')
    finally:
        if programmed:
            try:
                logged([*base,'-c',f'init; reset halt; flash write_image erase {tcl_path(backup)} 0x08000000; verify_image {tcl_path(backup)} 0x08000000; dump_image {tcl_path(restored)} 0x08000000 65536; shutdown'],directory,'restore-verify',report)
                report['flash_restored_byte_exact']=backup.read_bytes()==restored.read_bytes()
                if not report['flash_restored_byte_exact']: raise RuntimeError('Full Flash restore mismatch')
                logged([*base,'-c','init; reset run; shutdown'],directory,'reset-original',report)
            except Exception as error:
                code=1; report.update(status='FAIL_RECOVERY',recovery_error=str(error))
        report['exit_code']=code
        if backup.exists(): report['original_flash_sha256']=sha(backup)
        report['build_report_sha256']=sha(OUT/'build.json')
        write(directory/'report.json',report); write(OUT/stage/'latest.json',report)
    if code: raise RuntimeError(report.get('error',report.get('recovery_error','hardware failed')))
    if stage=='components':
        samples=np.asarray([x for r in report['captures'] if r['kind']=='profile' for x in r['components']],float)
        profile=dict(status='PASS_MEASURED_COMPONENT_PROFILE',units='DWT cycles',role='router_fit',seed=42,input_count=len(inputs),repetitions=3,component_names=COMPONENTS,mean_by_exit=samples.mean(axis=0).tolist(),min_by_exit=samples.min(axis=0).tolist(),max_by_exit=samples.max(axis=0).tolist(),report_sha256=sha(directory/'report.json'),report=str(directory/'report.json'),clock_hz=72000000)
        write(OUT/'component_profile.json',profile)
    print(json.dumps(dict(status=report['status'],captures=len(report['captures']),flash_restored=report.get('flash_restored_byte_exact'))))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['build','host-check','components','replay']); parser.add_argument('--resume',type=Path); args=parser.parse_args()
    if args.stage=='build': build()
    elif args.stage=='host-check': verify_host()
    else: device(args.stage,args.resume)
