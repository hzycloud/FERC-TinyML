"""Label-blind P14-E preparation and bounded instrument-relative diagnostics."""
import math
import random
import statistics

from p14_protocol import MODES, decision_bytes, fnv1a


def validate_build_identity(build, report_sha256):
    if report_sha256 != '9dab21b99c5db8707a1de733fa7e45ca8e58f3cf09090b87a0d6171ff660dc6a':
        raise ValueError('Only the reviewed P14-D final build report is accepted')
    for field, expected in (
        ('firmware_elf','53abee7bfeac0e956e313be8f7d73765f252455300f091a0b7f4432e3c0f1cda'),
        ('firmware_bin','51b15aceb3ae1db83f57c8d140e72dc7d35528693e156e4e037ecc2f9422d4e4'),
        ('host_reference','842dbc9ebf6a443a5ae83964120648ad604cc460493262a661a33563dce3eced')):
        if build.get('artifacts',{}).get(build.get(field)) != expected:
            raise ValueError('Consumed artifact is not the frozen P14-D '+field)


def select_inputs(data, roster):
    if (len(roster) < 256 or len(data) != len(roster)*1152
        or [int(r['row']) for r in roster] != list(range(len(roster)))
        or len({r['id'] for r in roster}) != len(roster)):
        raise ValueError('Incomplete or ambiguous canonical input order')
    return data[:256*1152], [dict(row=int(r['row']), id=r['id']) for r in roster[:256]]


def measurement_schedule(seed):
    rng = random.Random(seed)
    modes, rotations = list(MODES), list(range(5))
    rng.shuffle(modes)
    rng.shuffle(rotations)
    return [dict(block=block, position=position, mode=modes[(rotation+position) % 5], chunk=chunk)
            for block, rotation in enumerate(rotations)
            for position in range(5) for chunk in range(32)]


def validate_decisions(result, inputs, references, mode, target_ms):
    count = len(references)
    checksum = fnv1a(inputs)
    if (not 1 <= count <= 8 or len(inputs) != count*1152
        or (result['mode'],result['input_count'],result['target_ms']) != (mode,count,target_ms)
        or result['input_fnv'] != checksum or result['expected_input_fnv'] != checksum
        or len(result['first_results']) != count):
        raise ValueError('Submitted request differs from capture')
    repeated = 2166136261
    for _ in range(result['rounds']):
        for ref in references: repeated = fnv1a(decision_bytes(ref), repeated)
    fields = ('exit_index','prediction','accepted','score_calls','terminal_score_q15','backbone_macs')
    if (result['decision_fnv'] != repeated or any(actual[k] != ref[k]
        for actual,ref in zip(result['first_results'],references) for k in fields)):
        raise ValueError('First or repeated decision mismatch')
    expected_counts = [sum(ref['accepted'] for ref in references)] + [
        sum(ref['exit_index']==i for ref in references) for i in range(3)]
    if any(result[key] != result['rounds']*value for key,value in zip(
           ('accepted','exit0','exit1','exit2'),expected_counts)):
        raise ValueError('Aggregate decision counts differ')


def relative_integral(capture, zero_uv):
    """Integrate an instrument index, not calibrated watts or joules."""
    clock, duration, calls = capture['clock_hz'], capture['elapsed_cycles'], capture['calls']
    if (clock != 72000000 or not 0 < duration <= 360000000
        or type(calls) is not int or not 0 < calls <= 100000 or not math.isfinite(zero_uv)):
        raise ValueError('Invalid integral boundary')
    points, previous_end = [], -1
    for sample in capture['samples']:
        begin, end = sample['begin_cycles'], sample['end_cycles']
        value = sample['bus_voltage_raw_v']*(sample['shunt_uv']-zero_uv)
        if (not previous_end < begin <= end <= duration or not math.isfinite(value)
            or not math.isfinite(sample['bus_voltage_raw_v']) or sample['bus_voltage_raw_v'] <= 0
            or value <= 0):
            raise ValueError('Invalid relative observation; no clipping permitted')
        points.append(((begin+end)/2, value))
        previous_end = end
    if len(points) < 2 or not 0 <= capture['acquisition_cycles'] <= duration:
        raise ValueError('Incomplete relative observations')
    integral = points[0][0]*points[0][1] + (duration-points[-1][0])*points[-1][1]
    for (left, a), (right, b) in zip(points, points[1:]):
        integral += (right-left)*(a+b)/2
    per_call = integral/clock/calls
    if not math.isfinite(per_call) or per_call <= 0:
        raise ValueError('Nonfinite or nonpositive integrated relative index')
    return dict(relative_index_per_call=per_call,
                index_units='raw_bus_V * offset_corrected_shunt_uV * seconds / call; NOT joules',
                endpoint_hold_fraction=(points[0][0]+duration-points[-1][0])/duration,
                max_midpoint_gap_ms=max(b[0]-a[0] for a,b in zip(points,points[1:]))/clock*1000,
                observer_fraction=capture['acquisition_cycles']/duration,
                absolute_energy='NOT_ESTABLISHED')


def paired_summary(rows):
    expected = {(b,m,c) for b in range(5) for m in MODES for c in range(32)}
    if len(rows) != 800 or {(r['block'],r['mode'],r['chunk']) for r in rows} != expected:
        raise ValueError('Complete 5 x 5 x 32 study required; no partial summary')
    if any(not math.isfinite(r['relative_index_per_call']) or r['relative_index_per_call'] <= 0 for r in rows):
        raise ValueError('Invalid relative index')
    means = {(b,m):statistics.mean(r['relative_index_per_call'] for r in rows
             if r['block']==b and r['mode']==m) for b in range(5) for m in MODES}
    contrasts = [100*(means[b,'P']/means[b,'B2']-1) for b in range(5)]
    return dict(P_vs_B2_percent_by_block=contrasts, mean_percent=statistics.mean(contrasts),
                range_percent=[min(contrasts),max(contrasts)], independent_boards=1,
                replication='five temporal blocks, NOT five independent boards/subjects',
                absolute_energy='NOT_ESTABLISHED')
