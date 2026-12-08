"""Diagnose HHAR row interleaving before deciding how to segment recordings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ferc_tinyml.expanded_data import _archive_payload


def main():
    path = Path("data/raw/hhar.zip")
    with _archive_payload(path, "hhar") as archive:
        name = next(
            item for item in archive.namelist()
            if item.endswith("Phones_accelerometer.csv"))
        chunks = []
        with archive.open(name) as stream:
            for chunk in pd.read_csv(
                stream,
                chunksize=500_000,
                usecols=[
                    "Creation_Time", "x", "y", "z", "User", "Device", "gt"],
                dtype={"Creation_Time": "int64", "User": "string", "gt": "string"},
            ):
                chunks.append(
                    chunk[chunk["Device"] == "nexus4_1"].copy())
    frame = pd.concat(chunks, ignore_index=True)
    output = {
        "archive": str(path),
        "source": name,
        "rows": len(frame),
        "users": {},
    }
    for user, group in frame.groupby("User", sort=True):
        ordered = group.sort_values(
            ["Creation_Time", "gt"], kind="stable")
        times = group["Creation_Time"].to_numpy(dtype=np.int64)
        ordered_times = ordered["Creation_Time"].to_numpy(dtype=np.int64)
        dt = np.diff(ordered_times)
        raw_labels = ordered["gt"].to_numpy()
        labels = ordered["gt"].fillna("<NA>").to_numpy()
        breaks = np.ones(len(ordered), bool)
        breaks[1:] = (
            (labels[1:] != labels[:-1])
            | (np.diff(ordered_times) <= 0)
            | (np.diff(ordered_times) > 100_000_000)
        )
        segments = np.split(np.arange(len(ordered)), np.flatnonzero(breaks)[1:])
        segment_durations = [
            (ordered_times[item[-1]] - ordered_times[item[0]]) / 1e9
            for item in segments
        ]
        estimated_windows = sum(
            max(0, int(np.floor(
                (duration * 50 - 128) / 64)) + 1)
            for duration in segment_durations
        )
        label_runs = (np.flatnonzero(
            np.r_[True, labels[1:] != labels[:-1]])).size
        output["users"][str(user)] = {
            "rows": len(group),
            "source_nonpositive_steps": int((np.diff(times) <= 0).sum()),
            "source_gap_gt_100ms": int((np.diff(times) > 100_000_000).sum()),
            "sorted_gap_gt_100ms": int((dt > 100_000_000).sum()),
            "sorted_zero_steps": int((dt == 0).sum()),
            "duration_seconds": float((ordered_times[-1] - ordered_times[0]) / 1e9),
            "label_runs": int(label_runs),
            "valid_segments": len(segments),
            "segment_duration_p50": float(np.median(segment_durations)),
            "segment_duration_max": float(np.max(segment_durations)),
            "estimated_windows_after_sort": int(estimated_windows),
            "labels": ordered["gt"].value_counts().sort_index().to_dict(),
            "missing_labels": int(pd.isna(raw_labels).sum()),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
