"""Generate review-revision analyses from archived results only."""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ferc_tinyml.review_revision import build_review_revision_outputs  # noqa: E402


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    payload = build_review_revision_outputs(root)
    tracked_status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain",
         "--untracked-files=no"],
        text=True,
    ).strip()
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    outputs = (
        "papers/manuscript_docx/source_data/review_revision.json",
        "papers/manuscript_docx/source_data/fig4_mcu_cycles_quantiles.csv",
        "papers/manuscript_docx/source_data_zh/review_revision.json",
        "papers/manuscript_docx/source_data_zh/fig4_mcu_cycles_quantiles.csv",
        "reports/review_revision_results.json",
        "reports/review_revision_results.md",
    )
    evidence = {
        "status": payload["status"],
        "command": " ".join([Path(sys.executable).name, *sys.argv[1:]]),
        "exit_code": 0,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "tracked_working_tree_dirty": bool(tracked_status),
        "source_hashes": payload["source_hashes"],
        "artifacts": {
            relative: _sha256(root / relative) for relative in outputs
        },
        "boundaries": payload["boundaries"],
    }
    output = root / "reports" / "review_revision_execution.json"
    output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({
        "status": payload["status"],
        "source_revision": revision,
        "tracked_working_tree_dirty": bool(tracked_status),
        "artifacts": len(outputs),
    }, indent=2))


if __name__ == "__main__":
    main()
