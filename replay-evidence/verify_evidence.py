"""Verify frozen V4 companion evidence using only Python's standard library."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
FIELDS = struct.Struct("<BBBBiII6s2x")
MODES = ("B0", "B1", "B2", "P-old", "Full", "P15-Control", "P15-A", "P15-B", "P15-C", "P15-Final")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def quantile(values, q):
    ordered = sorted(values)
    lower = int(position := q * (len(ordered) - 1))
    return ordered[lower] + (ordered[min(lower + 1, len(ordered)-1)] - ordered[lower]) * (position - lower)

def verify_replay():
    device_data = (ROOT / "replay/device-result-records.bin").read_bytes()
    host_data = (ROOT / "replay/host-c-result-records.bin").read_bytes()
    ledger = rows("replay/capture-index.csv")
    seen = 0
    assert len(ledger) == 588
    for i, batch in enumerate(ledger):
        assert int(batch["batch"]) == i and int(batch["first_window"]) == seen
        start = seen * 10 * FIELDS.size
        seen += int(batch["windows"])
        end = seen * 10 * FIELDS.size
        assert digest(device_data[start:end]) == batch["result_payload_sha256"]
    data = rows("data/fig07_mcu_cycles_raw.csv")
    assert seen == 4698
    assert len(data) == len(device_data) // FIELDS.size == len(host_data) // FIELDS.size == 46980
    summaries = defaultdict(list)
    pairs = defaultdict(dict)
    for i, (d, h, r) in enumerate(zip(FIELDS.iter_unpack(device_data), FIELDS.iter_unpack(host_data), data)):
        assert d[:6] + d[7:] == h[:6] + h[7:], i
        assert h[6] == 0, i
        assert int(r["global_input_index"]) == i // 10 and r["method"] == MODES[i % 10], i
        names = ("exit_index", "prediction", "accepted", "score_head_calls", "terminal_score_q15", "backbone_macs", "cycles")
        assert d[:7] == tuple(int(r[name]) for name in names), i
        pred, accepted, label = d[1], d[2], int(r["label"])
        wrong = accepted and pred != label
        assert int(r["wrong_accepted"]) == wrong
        summaries[r["method"]].append(d[6])
        if r["method"] in ("B2", "P15-Final"):
            key = (r["global_input_index"], r["window_id"], r["subject_id"], r["label"])
            pairs[key][r["method"]] = (d[0], d[6], "wrong" if wrong else "correct" if accepted else "reject")
    for summary in rows("data/fig07_mcu_cycles_summary.csv"):
        c = summaries[summary["method"]]
        assert int(summary["sample_count"]) == len(c)
        assert math.isclose(float(summary["mean_cycles"]), sum(c) / len(c))
        assert math.isclose(float(summary["p95_cycles"]), quantile(c, .95))
    groups = defaultdict(list)
    transitions = Counter()
    for modes in pairs.values():
        b, f = modes["B2"], modes["P15-Final"]
        assert f[0] <= b[0]
        groups[f[0] < b[0]].append(f[1] - b[1])
        transitions[b[2], f[2]] += 1
        if (b[2], f[2]) == ("wrong", "reject"):
            assert f[0] < b[0]
    assert len(groups[True]) == 174 and sum(groups[True]) == -188590203
    assert len(groups[False]) == 4524 and sum(groups[False]) == 122507205
    assert transitions == Counter({("correct", "correct"): 3665, ("reject", "reject"): 748,
        ("wrong", "wrong"): 256, ("wrong", "reject"): 19, ("correct", "reject"): 5, ("reject", "correct"): 5})
    print("Replay: 588 payloads, 4,698 paired windows, 46,980 device/Host-C field matches and cycle records")

def binomial_cdf(n, m, p):
    return sum(math.exp(math.log(math.comb(n, k)) + k*math.log(p) + (n-k)*math.log1p(-p)) for k in range(m+1))

def verify_calibration():
    cert = json.loads((ROOT / "calibration/q15-cic.json").read_text(encoding="utf-8"))
    pilot = list(FIELDS.iter_unpack((ROOT / "calibration/pilot-initial-results.bin").read_bytes()))
    cal = list(FIELDS.iter_unpack((ROOT / "calibration/cic-cal-initial-results.bin").read_bytes()))
    labels = [int(r["label"]) for r in rows("calibration/cic-cal-labels.csv")]
    assert len(pilot) == 1710 * 10 and len(cal) == 1649 * 10 and len(labels) == 1649
    for slot, name in enumerate(MODES[5:], start=5):
        family = cert["families"][name]
        grid = sorted({round(quantile([r[4] for r in pilot[slot::10]], q/10)) for q in range(1, 10)})
        assert grid == family["candidates"]
        accepted_threshold = None
        for idx, step in enumerate(family["steps"]):
            limit = grid[idx]
            predictions = [(r[1], y) for r, y in zip(cal[slot::10], labels) if r[4] <= limit]
            n, m = len(predictions), sum(pred != y for pred, y in predictions)
            assert (limit, n, m) == (step["threshold"], step["n"], step["m"])
            upper = step["upper_bound"]
            if n == 0 or m == n:
                assert upper == 1
            else:
                assert math.isclose(binomial_cdf(n, m, upper), cert["delta"], rel_tol=1e-8)
            passed = upper <= cert["risk"]
            assert passed == step["certified"]
            if not passed:
                assert idx == family["stopped_index"] == len(family["steps"]) - 1
                break
            accepted_threshold = limit
        else:
            assert len(family["steps"]) == len(grid) and family["stopped_index"] is None
        assert accepted_threshold == family["threshold"] and (accepted_threshold is None) == family["null"]
    print("Calibration: five Pilot grids, ordered counts, CP upper bounds and frozen thresholds verified")

def verify_manifest():
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert digest((ROOT / name).read_bytes()) == sha, name

if __name__ == "__main__":
    verify_manifest()
    verify_replay()
    verify_calibration()
    assert len(rows("data/matching_complete.csv")) == 140
    print("Archive checks passed")

