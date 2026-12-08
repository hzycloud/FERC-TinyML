import json
from pathlib import Path

import numpy as np
import pytest

from ferc_tinyml.p12 import (
    Q15_ONE,
    quantize_uint8,
    resource_margin,
    validate_q15_parameters,
)


def test_input_quantization_handles_min_max_and_saturation():
    scale = 0.125
    zero = 128
    assert quantize_uint8(-100.0, scale, zero) == 0
    assert quantize_uint8(100.0, scale, zero) == 255
    assert quantize_uint8(-16.0, scale, zero) == 0
    assert quantize_uint8(15.875, scale, zero) == 255
    assert quantize_uint8(0.0, scale, zero) == 128


def test_q15_parameter_ranges_cover_signed_overflow_boundaries():
    validate_q15_parameters(
        multipliers=[-(2**31 - 1), 0, 2**31 - 1],
        biases=[-(2**31), 0, 2**31 - 1],
        q15_values=[-Q15_ONE, 0, Q15_ONE],
    )
    with pytest.raises(ValueError, match='Q31'):
        validate_q15_parameters(multipliers=[2**31], biases=[0], q15_values=[0])
    with pytest.raises(ValueError, match='Q15'):
        validate_q15_parameters(
            multipliers=[0], biases=[0], q15_values=[Q15_ONE + 1]
        )


def test_resource_margin_uses_static_sram_plus_stack_and_flash():
    result = resource_margin(
        flash_bytes=11622,
        static_sram_bytes=2873,
        stack_bytes=2048,
        flash_limit=65536,
        sram_limit=20480,
    )
    assert result['fits'] is True
    assert result['flash_headroom'] == 65536 - 11622
    assert result['sram_headroom'] == 20480 - (2873 + 2048)
    assert resource_margin(65537, 0, 0, 65536, 20480)['fits'] is False


def test_archived_frozen_export_is_complete_and_hash_sealed():
    root = Path(__file__).resolve().parents[1]
    generated = root / 'firmware/stm32f103/generated'
    manifest = json.loads(
        (generated / 'manifest.json').read_text(encoding='utf-8')
    )
    assert manifest['stage'] == 'Q15_COMPLETE_POLICY_EXPORT'
    assert manifest['status'] == 'COMPLETED'
    assert manifest['firmware_arithmetic'] == 'integer_only'
    assert manifest['float_ops'] == []
    assert set(manifest['artifacts']) == {
        'fixed_policy.json',
        'fixed_test_metrics.json',
        'golden_data.c',
        'golden_data.h',
        'model_data.c',
        'model_data.h',
        'policy_data.c',
        'policy_data.h',
    }
    policy = json.loads(
        (generated / 'fixed_policy.json').read_text(encoding='utf-8')
    )
    assert policy['risk_certificate'] is False
    assert policy['statistical_guarantee_applicable_to_har'] is False
    assert policy['cic_thresholds_logit_q15']['corrected'] == 23883
    assert np.all(
        np.diff(policy['cic_candidates_logit_q15']['corrected']) > 0
    )
