"""Compile and execute the actual integer firmware, not a Python surrogate."""
import subprocess
import sys
from pathlib import Path


def test_selected_firmware_matches_shared_trace_and_skips_early_heads(tmp_path):
    root = Path(__file__).resolve().parents[1]
    firmware = root / 'firmware/stm32f103'
    executable = tmp_path / 'host_selected_test.exe'
    sources = ['src/ferc_engine.c', 'src/ferc_policy.c',
               'generated/model_data.c', 'generated/policy_data.c',
               'generated/golden_data.c', 'tests/host_selected_test.c']
    subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-std=c11',
                    '-O2', '-Wall', '-Wextra', '-Werror',
                    '-Iinclude', '-Igenerated', *sources,
                    '-o', str(executable)], cwd=firmware, check=True)
    completed = subprocess.run([str(executable)], check=True,
                               capture_output=True, text=True)
    assert '4 golden + 32 stress' in completed.stdout
