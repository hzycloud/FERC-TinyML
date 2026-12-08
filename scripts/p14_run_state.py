"""Immutable P14-E run identity and atomic checkpoint hash chain."""
import datetime
import hashlib
import json
import os
from pathlib import Path


INITIAL_CHAIN = hashlib.sha256(b"").hexdigest()


def canonical_sha256(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha_file(path):
    path = Path(path)
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"Checkpoint report is unavailable: {path}") from error


def _atomic_write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    data = json.dumps(value, indent=2, sort_keys=True)+"\n"
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _validate_schedule(schedule):
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("A nonempty frozen study schedule is required")
    seen = set()
    for item in schedule:
        if (
            not isinstance(item, dict)
            or type(item.get("block")) is not int
            or item.get("mode") not in ("B0", "B1", "B2", "P", "full")
            or type(item.get("chunk")) is not int
        ):
            raise ValueError("Invalid study schedule item")
        key = (item["block"], item["mode"], item["chunk"])
        if key in seen:
            raise ValueError("Duplicate study schedule tuple")
        seen.add(key)
    return seen


def _expected_items(schedule, warmup_chunks):
    if type(warmup_chunks) is not int or not 0 <= warmup_chunks <= 10000:
        raise ValueError("Invalid warmup chunk count")
    items = [
        {
            "phase": "warmup",
            "sequence": sequence,
            "block": None,
            "mode": "full",
            "chunk": sequence,
        }
        for sequence in range(warmup_chunks)
    ]
    items.extend(
        {
            "phase": "study",
            "sequence": sequence,
            "block": item["block"],
            "mode": item["mode"],
            "chunk": item["chunk"],
        }
        for sequence, item in enumerate(schedule)
    )
    return items


def _next_ref(item):
    return None if item is None else {
        "phase": item["phase"],
        "sequence": item["sequence"],
    }


def _read_run(run_dir):
    path = Path(run_dir)/"run.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("run.json is missing or invalid") from error


def _verify_run(run_dir, schedule):
    run_dir = Path(run_dir)
    identity = _read_run(run_dir)
    expected_count = len(schedule)
    if (
        identity.get("format") != "P14E_RUN_V1"
        or identity.get("schedule_sha256") != canonical_sha256(schedule)
        or identity.get("study_schedule_count") != expected_count
    ):
        raise ValueError("Run identity does not match the frozen schedule")
    metadata = identity.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata is missing")
    return identity, _expected_items(schedule, metadata.get("warmup_chunks"))


def create_run(run_dir, metadata, schedule):
    run_dir = Path(run_dir)
    _validate_schedule(schedule)
    if not isinstance(metadata, dict) or _expected_items(
        schedule, metadata.get("warmup_chunks")
    ) is None:
        raise ValueError("Run metadata is invalid")
    try:
        run_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("Run directory already exists") from error
    identity = {
        "format": "P14E_RUN_V1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "metadata": metadata,
        "schedule_sha256": canonical_sha256(schedule),
        "study_schedule_count": len(schedule),
    }
    checkpoint = {
        "format": "P14E_CHECKPOINT_V1",
        "accepted": [],
        "accepted_count": 0,
        "chain_sha256": INITIAL_CHAIN,
        "next": _next_ref(_expected_items(schedule, metadata["warmup_chunks"])[0]),
    }
    _atomic_write_json(run_dir/"run.json", identity)
    _atomic_write_json(run_dir/"checkpoint.json", checkpoint)
    return identity


def _record_matches_expected(record, expected):
    return all(record.get(key) == expected[key] for key in expected)


def _record_schema(record):
    if not isinstance(record, dict):
        raise ValueError("Checkpoint record must be an object")
    if (
        not isinstance(record.get("report"), str)
        or not isinstance(record.get("report_sha256"), str)
        or len(record["report_sha256"]) != 64
        or not isinstance(record.get("relative_index_per_call"), (int, float))
    ):
        raise ValueError("Checkpoint record schema is invalid")


def advance_checkpoint(run_dir, record, schedule):
    run_dir = Path(run_dir)
    _, expected = _verify_run(run_dir, schedule)
    checkpoint = load_checkpoint(run_dir, schedule)
    next_index = checkpoint["accepted_count"]
    if next_index >= len(expected):
        raise ValueError("Checkpoint is already complete")
    _record_schema(record)
    if not _record_matches_expected(record, expected[next_index]):
        raise ValueError("Record does not match the next frozen schedule item")
    if _sha_file(record["report"]) != record["report_sha256"]:
        raise ValueError("Record report SHA256 does not match its file")
    accepted = list(checkpoint["accepted"])
    accepted.append(dict(record))
    chain = hashlib.sha256(
        (checkpoint["chain_sha256"]+canonical_sha256(record)).encode("utf-8")
    ).hexdigest()
    next_item = expected[next_index+1] if next_index+1 < len(expected) else None
    updated = {
        "format": "P14E_CHECKPOINT_V1",
        "accepted": accepted,
        "accepted_count": len(accepted),
        "chain_sha256": chain,
        "next": _next_ref(next_item),
    }
    _atomic_write_json(run_dir/"checkpoint.json", updated)
    return updated


def load_checkpoint(run_dir, schedule):
    run_dir = Path(run_dir)
    _, expected = _verify_run(run_dir, schedule)
    path = run_dir/"checkpoint.json"
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("checkpoint.json is missing or invalid") from error
    if checkpoint.get("format") != "P14E_CHECKPOINT_V1":
        raise ValueError("Unknown checkpoint format")
    accepted = checkpoint.get("accepted")
    if not isinstance(accepted, list) or checkpoint.get("accepted_count") != len(accepted):
        raise ValueError("Checkpoint accepted count is inconsistent")
    if len(accepted) > len(expected):
        raise ValueError("Checkpoint has more records than the frozen schedule")
    chain = INITIAL_CHAIN
    seen = set()
    for index, record in enumerate(accepted):
        _record_schema(record)
        if not _record_matches_expected(record, expected[index]):
            raise ValueError("Checkpoint is not a contiguous schedule prefix")
        key = (record["phase"], record["sequence"])
        if key in seen:
            raise ValueError("Checkpoint contains a duplicate record")
        seen.add(key)
        if _sha_file(record["report"]) != record["report_sha256"]:
            raise ValueError("Checkpoint report content changed")
        chain = hashlib.sha256(
            (chain+canonical_sha256(record)).encode("utf-8")
        ).hexdigest()
    if checkpoint.get("chain_sha256") != chain:
        raise ValueError("Checkpoint hash chain is invalid")
    next_item = expected[len(accepted)] if len(accepted) < len(expected) else None
    if checkpoint.get("next") != _next_ref(next_item):
        raise ValueError("Checkpoint next item is inconsistent")
    return checkpoint
