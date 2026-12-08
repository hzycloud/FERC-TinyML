from pathlib import Path
import subprocess
import sys

from ferc_tinyml.p12 import (
    can_continue_q15,
    continue_route_q15,
    terminal_accept_q15,
)


def test_route_boundary_equality_stops_and_strictly_greater_continues():
    assert continue_route_q15(
        score=19661,
        threshold=19661,
        exit_index=0,
        next_exit_cost=43664,
        budget=74528,
    ) is False
    assert continue_route_q15(
        score=19662,
        threshold=19661,
        exit_index=0,
        next_exit_cost=43664,
        budget=74528,
    ) is True
    assert can_continue_q15(2, 74528, 74528) is False
    assert can_continue_q15(1, 74529, 74528) is False


def test_terminal_accept_equality_and_null_semantics():
    assert terminal_accept_q15(23883, 23883, is_null=False) is True
    assert terminal_accept_q15(23884, 23883, is_null=False) is False
    assert terminal_accept_q15(-10**6, 23883, is_null=True) is False


def test_actual_host_c_policy_boundary_probe_passes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    firmware = root / 'firmware/stm32f103'
    executable = tmp_path / 'host_p12_boundaries.exe'
    sources = [
        'src/ferc_engine.c',
        'src/ferc_policy.c',
        'generated/model_data.c',
        'generated/policy_data.c',
        'tests/host_p12_boundaries.c',
    ]
    subprocess.run(
        [
            sys.executable,
            '-m',
            'ziglang',
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Werror',
            '-Iinclude',
            '-Igenerated',
            *sources,
            '-o',
            str(executable),
        ],
        cwd=firmware,
        check=True,
    )
    result = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == (
        'PASS: P12 threshold equality, rejection, budget and deepest-exit boundaries'
    )


def test_actual_host_c_selected_policy_replay_passes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    firmware = root / 'firmware/stm32f103'
    executable = tmp_path / 'host_selected_p12.exe'
    sources = [
        'src/ferc_engine.c',
        'src/ferc_policy.c',
        'generated/model_data.c',
        'generated/policy_data.c',
        'generated/golden_data.c',
        'tests/host_selected_test.c',
    ]
    subprocess.run(
        [
            sys.executable,
            '-m',
            'ziglang',
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Werror',
            '-Iinclude',
            '-Igenerated',
            *sources,
            '-o',
            str(executable),
        ],
        cwd=firmware,
        check=True,
    )
    result = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True
    )
    assert 'PASS: 4 golden + 32 stress inputs, five independent modes' in (
        result.stdout
    )
