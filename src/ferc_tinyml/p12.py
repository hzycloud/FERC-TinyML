"""P12 deployment checks for the frozen P-old complete policy."""
from dataclasses import dataclass

import numpy as np

Q15_ONE = 1 << 15
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
Q31_LIMIT = 1 << 31


def quantize_uint8(value, scale, zero_point):
    """Quantize one real input with saturating round-to-nearest."""
    scale = float(scale)
    zero_point = int(zero_point)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('input scale must be finite and positive')
    if not 0 <= zero_point <= 255:
        raise ValueError('input zero point must be in [0,255]')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('input value must be finite')
    return int(np.clip(np.rint(value / scale + zero_point), 0, 255))


def validate_q15_parameters(multipliers, biases, q15_values):
    """Reject values that violate the exported integer representation."""
    multipliers = np.asarray(multipliers, dtype=np.int64)
    biases = np.asarray(biases, dtype=np.int64)
    q15_values = np.asarray(q15_values, dtype=np.int64)
    if np.any(multipliers >= Q31_LIMIT) or np.any(multipliers < -Q31_LIMIT):
        raise ValueError('Q31 multiplier outside signed range')
    if np.any(biases > INT32_MAX) or np.any(biases < INT32_MIN):
        raise ValueError('int32 bias outside signed range')
    if np.any(q15_values > Q15_ONE) or np.any(q15_values < -Q15_ONE):
        raise ValueError('Q15 value outside [-ONE,ONE]')
    return True


def resource_margin(flash_bytes, static_sram_bytes, stack_bytes,
                    flash_limit=65536, sram_limit=20480):
    flash_bytes = int(flash_bytes)
    static_sram_bytes = int(static_sram_bytes)
    stack_bytes = int(stack_bytes)
    if min(flash_bytes, static_sram_bytes, stack_bytes) < 0:
        raise ValueError('resource byte counts must be nonnegative')
    sram_total = static_sram_bytes + stack_bytes
    return dict(
        fits=flash_bytes <= flash_limit and sram_total <= sram_limit,
        flash_bytes=flash_bytes,
        flash_limit=flash_limit,
        flash_headroom=flash_limit - flash_bytes,
        sram_total=sram_total,
        sram_limit=sram_limit,
        sram_headroom=sram_limit - sram_total,
    )


def can_continue_q15(exit_index, next_exit_cost, budget):
    """Whether a nonterminal next exit is budget-reachable."""
    exit_index = int(exit_index)
    if exit_index < 0:
        raise ValueError('exit index must be nonnegative')
    return exit_index < 2 and int(next_exit_cost) <= int(budget)


def continue_route_q15(score, threshold, exit_index, next_exit_cost, budget):
    """Frozen route: equality stops; only strictly higher scores continue."""
    return bool(
        can_continue_q15(exit_index, next_exit_cost, budget)
        and int(score) > int(threshold)
    )


def terminal_accept_q15(score, threshold, is_null=False):
    """Frozen CIC gate: accept iff non-NULL and score <= threshold."""
    if is_null:
        return False
    if threshold is None:
        raise ValueError('non-NULL threshold required')
    return int(score) <= int(threshold)


def agreement(expected, actual):
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError('nonempty aligned arrays required')
    return float(np.mean(expected == actual))


@dataclass(frozen=True)
class DecisionParityThresholds:
    exit_agreement: float = .99
    prediction_agreement: float = .99
    acceptance_agreement: float = .99

    def assess(self, *, exits, predictions, acceptance):
        values = dict(
            exits=float(exits),
            predictions=float(predictions),
            acceptance=float(acceptance),
        )
        passed = (
            values['exits'] >= self.exit_agreement
            and values['predictions'] >= self.prediction_agreement
            and values['acceptance'] >= self.acceptance_agreement
        )
        return dict(
            status='PASS' if passed else 'FAIL',
            agreements=values,
            minimums=dict(
                exits=self.exit_agreement,
                predictions=self.prediction_agreement,
                acceptance=self.acceptance_agreement,
            ),
        )
