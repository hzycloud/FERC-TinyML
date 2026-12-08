"""Build the five-dataset evidence report from frozen study summaries."""
import argparse
from pathlib import Path
import subprocess

from ferc_tinyml.expanded_aggregation import load_expansion, write_expansion_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/five-dataset-expansion"))
    args = parser.parse_args()
    result = load_expansion(args.results_root)
    result["analysis_source_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    result["tracked_analysis_code_clean"] = not bool(subprocess.check_output(
        [
            "git", "status", "--porcelain", "--untracked-files=no",
            "--", "src", "scripts", "tests", "configs",
        ],
        text=True).strip())
    result["untracked_files_present"] = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        text=True).strip())
    write_expansion_report(result, args.output)
    for dataset in result["datasets"]:
        print(
            dataset["dataset"],
            "PASS" if dataset["paper_positive_support"] else "NOT_RETAINED",
            f"{dataset['passing_studies']}/{dataset['study_count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
