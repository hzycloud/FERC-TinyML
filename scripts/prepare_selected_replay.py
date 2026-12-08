"""Prepare all frozen test windows and prove selected C path parity on the host."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ferc_tinyml.stm32_protocol import BENCHMARK_MODES, build_benchmark_request
from build_selected_firmware import verify_generated_artifacts, verify_selected_build

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/selected-replay')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/selected_replay.json')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    comparison = json.loads((ROOT / 'reports/final_only_comparison.json').read_text(encoding='utf-8'))
    generated = ROOT / 'firmware/stm32f103/generated'
    model = verify_generated_artifacts(generated)
    build_report_path = ROOT / 'reports/stm32_selected_build.json'
    build = verify_selected_build(build_report_path)
    if build['generated_manifest_sha256'] != sha(generated / 'manifest.json'):
        raise ValueError('Selected build uses a different generated manifest')
    prepared = ROOT / 'data/prepared/motionsense/windows.npz'
    p2 = ROOT / 'results/m5-motionsense-five-seed-p2-s42/manifest.json'
    m2 = ROOT / 'results/m5-motionsense-five-seed-m2-s42/manifest.json'
    archived_hashes = {name.replace('\\', '/'): value
                       for name, value in comparison['input_sha256'].items()}
    if sha(prepared) != archived_hashes[prepared.relative_to(ROOT).as_posix()]:
        raise ValueError('Prepared dataset digest changed')
    if sha(p2) != model['source_p2_manifest_sha256'] or sha(m2) != model['source_m2_manifest_sha256']:
        raise ValueError('Frozen model/policy provenance mismatch')
    with np.load(prepared, allow_pickle=False) as data:
        take = data['role'].astype(str) == 'test'
        x = (data['x'][take] - data['mean']) / data['scale']
        ids = data['ids'][take].astype(str)
        subjects, labels = data['subject'][take], data['y'][take]
    if len(ids) != 4698 or len(set(ids)) != len(ids):
        raise ValueError('Expected all 4698 unique frozen test windows')
    if sorted(set(subjects.tolist())) != comparison['test_subjects']:
        raise ValueError('Unexpected test subjects')
    # Original prepared-row order is frozen; IDs accompany each request.
    inputs = np.clip(np.rint(x / model['input_scale'] + model['input_zero_point']),
                     0, 255).astype(np.uint8)
    binary = args.output / 'inputs.u8'
    binary.write_bytes(inputs.tobytes())
    windows = args.output / 'windows.csv'
    with windows.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['row', 'id', 'subject', 'label'])
        writer.writerows((i, sample_id, int(subject), int(label))
                         for i, (sample_id, subject, label) in enumerate(zip(ids, subjects, labels)))
    frames = args.output / 'requests-v2.bin'
    with frames.open('wb') as stream:
        for mode in BENCHMARK_MODES:
            for _ in range(20):
                stream.write(build_benchmark_request(inputs[0].tobytes(), mode))
        for i, window in enumerate(inputs):
            for offset in range(5):
                mode = BENCHMARK_MODES[(i + offset) % 5]
                stream.write(build_benchmark_request(window.tobytes(), mode))
    firmware = ROOT / 'firmware/stm32f103'
    executable = args.output / 'host_selected_replay.exe'
    compile_command = [sys.executable, '-m', 'ziglang', 'cc', '-O2',
                       '-Wall', '-Wextra', '-Werror', '-Iinclude', '-Igenerated',
                       'src/ferc_engine.c', 'src/ferc_policy.c', 'generated/model_data.c',
                       'generated/policy_data.c', 'tests/host_selected_replay.c',
                       '-o', str(executable.resolve())]
    subprocess.run(compile_command, cwd=firmware, check=True)
    expected = args.output / 'expected-c-decisions.csv'
    with expected.open('wb') as stream:
        subprocess.run([str(executable.resolve()), str(binary.resolve())],
                       check=True, stdout=stream)
    with expected.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(inputs) * 5:
        raise ValueError('Incomplete host parity results')
    source_inputs = [prepared, p2, m2, generated / 'manifest.json',
                     build_report_path, Path(__file__),
                     ROOT / 'src/ferc_tinyml/stm32_protocol.py',
                     ROOT / 'scripts/build_selected_firmware.py',
                     ROOT / 'scripts/verify_p7.py',
                     firmware / 'tests/host_selected_replay.c']
    source_inputs += [firmware / name for name in
                     ('src/ferc_engine.c', 'src/ferc_policy.c',
                      'generated/model_data.c', 'generated/policy_data.c')]
    source_inputs += list((firmware / 'include').glob('*.h'))
    source_inputs += list(generated.glob('*.h'))
    report = dict(
        status='PASS_SELECTED_HOST_REPLAY', seed=42, windows=len(inputs),
        modes=list(BENCHMARK_MODES), mode_evaluations=len(rows),
        comparisons='Each selected mode vs legacy C Q15 trace; full vs final head evidence',
        source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip()),
        command=sys.argv, compile_command=compile_command, exit_code=0,
        python=sys.version, numpy=np.__version__,
        compiler=subprocess.check_output([sys.executable, '-m', 'ziglang', 'version'], text=True).strip(),
        selected_build_report_sha256=sha(build_report_path),
        selected_firmware_sha256={k.replace('\\', '/'): v for k, v in build['artifacts'].items()}[
            'firmware/stm32f103/build/selected/firmware.bin'],
        ordering='Prepared test-row order; cyclic mode rotation starting at row index modulo 5',
        warmup_per_mode=20, warmup_window=str(ids[0]),
        measured_repeats_per_window_per_mode=1,
        request_frames=100 + len(rows), frame_bytes=1164,
        input_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_inputs},
        artifacts={str(p): sha(p) for p in (binary, windows, frames, expected, executable)},
        hardware_status='NOT_RUN', latency='NOT_MEASURED', energy='NOT_MEASURED',
        scope='Host C parity and prepared UART frames only. No new accuracy, timing, energy or IID claim.')
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: report[k] for k in ('status', 'windows', 'mode_evaluations', 'hardware_status')}))


if __name__ == '__main__':
    main()
