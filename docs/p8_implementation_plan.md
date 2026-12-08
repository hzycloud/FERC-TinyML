# P8 Paper Artifact Implementation Plan

> **For agentic workers:** implement directly with the tests below. The
> approved P0–P8 plan and the user's continuous-execution instruction apply.

**Goal:** Build a deterministic, third-party-reproducible paper artifact bundle
from committed results without inventing hardware measurements or strengthening
the scientific claims.

**Architecture:** A Python-standard-library builder reads only committed CSV,
JSON, configuration and figure artifacts. It validates row counts, NULL
policies and `NOT_MEASURED` fields, then generates normalized CSVs, three-line
LaTeX tables, Markdown summaries, conditional contribution language, editable
SVG diagrams and a SHA256 result index. A one-command smoke rebuilds into a
temporary directory and byte-compares every generated artifact.

**Tech Stack:** Python 3.10+ standard library, Markdown, CSV, JSON, LaTeX table
fragments, SVG, Bash and PowerShell.

**Spec:** `ferc_codex_package/FERC_TinyML_Codex_Execution_Plan.md`, P8 and the
repository `AGENTS.md`.

## Global Constraints

- P8 reads committed results, never ignored model weights or final-test rows.
- B2/P remain NULL wherever the source result says CIC returned NULL.
- Hardware fields remain `NOT_MEASURED` until a real board result exists.
- Claims use conditional language and attribute EEFP, CIC and TinyHAR-UQ.
- No unmeasured accuracy gain, latency, memory, energy or risk guarantee.
- Major figures must be generated from reproducible source data.
- `python3 -I scripts/run_p8.py --check` must work without third-party packages.

## File Structure

- `src/ferc_tinyml/paper_artifacts.py`: validation, generation and hash index.
- `tests/test_paper_artifacts.py`: red/green contract tests.
- `scripts/run_p8.py`: command-line build/check wrapper.
- `scripts/run_p8_smoke.sh` and `.ps1`: one-command gate.
- `reports/results_summary.md`: generated paper-result summary.
- `docs/paper_contributions_draft.md`: generated conditional contribution text.
- `papers/tables/`: normalized CSV and LaTeX tables.
- `papers/figures/`: copied quantitative figures plus generated diagrams.
- `papers/result_index.json`: source and output SHA256 index.
- `papers/README.md`: generated artifact map.
- `docs/p8_method.md`, `reports/p8_results.md`, `reports/progress.md`.

## Review Focus

- Missing or renamed CSV columns must fail rather than silently emit blank cells.
- NULL CIC policies must render as `NULL/0` and never be dropped.
- CIs may cross 0 or 1; tables must not clamp them into stronger evidence.
- `NOT_MEASURED` hardware fields must remain visible in text and figures.
- Rebuilding outputs must be byte-identical across clean runs and environments.

---

### Task 1: Validated deterministic builder

**Files:**
- Create: `src/ferc_tinyml/paper_artifacts.py`
- Create: `tests/test_paper_artifacts.py`
- Create: `scripts/run_p8.py`

**Interfaces:**
- Produces: `build_paper_artifacts(root: Path, output_root: Path | None = None) -> dict`
- Produces: `verify_paper_artifacts(root: Path) -> dict`
- Produces: `python3 -I scripts/run_p8.py --check`

- [x] Write tests that require 16 main summary rows, 32 robustness rows, 28
  paired-effect rows, null B2/P rows, and `NOT_MEASURED` hardware.
- [x] Run the tests and confirm the missing builder fails.
- [x] Implement strict header/row validation and deterministic generation.
- [x] Re-run tests and require PASS.

### Task 2: Tables, summaries and claim boundary

**Files:**
- Generate: `reports/results_summary.md`
- Generate: `docs/paper_contributions_draft.md`
- Generate: `papers/tables/*.csv`, `papers/tables/*.tex`

**Interfaces:**
- Main table contains eight primary rows at epsilon `.10`.
- Sensitivity table contains all 16 epsilon `.10/.05` rows.
- Robustness and paired-effect tables preserve intervals and p-values.
- Hardware table reports link-time values and every unmeasured field.

- [x] Add tests asserting table row counts, three-line rules and explicit NULL.
- [x] Implement CSV/LaTeX/Markdown rendering.
- [x] Assert no unconditional superiority, first-ever or risk-guarantee text.
- [x] Re-run tests and require PASS.

### Task 3: Publication figures and normalized index

**Files:**
- Generate: `papers/figures/*`
- Generate: `papers/result_index.json`
- Generate: `papers/README.md`

- [x] Add tests for byte-copying all four P6 figures in SVG/PDF/PNG.
- [x] Generate method-flow, claim-status and hardware-resource SVG diagrams.
- [x] Index source/config/acceptance and output hashes.
- [x] Rebuild twice and assert byte identity.

### Task 4: Reproducibility gate and handoff

**Files:**
- Create: `scripts/run_p8_smoke.sh`, `scripts/run_p8_smoke.ps1`
- Create: `docs/p8_method.md`, `reports/p8_results.md`
- Modify: `README.md`, `docs/reproducibility.md`, `docs/limitations.md`,
  `reports/progress.md`

- [x] Run the P8 smoke in an isolated standard-library Python environment.
- [x] Run the focused and full tests.
- [x] Run `--check` twice and compare the complete generated tree.
- [x] Commit `phase-P8: ...` and record unresolved hardware measurements and
  WISDM protocol limitations.
- [x] Merge the verified P8 branch into `main`.

## Self-review

The plan covers all P8 outputs, uses committed evidence only, preserves NULL
and unmeasured states, generates the major tables/figures by script, and gives
a fresh-environment one-command gate. Manuscript prose beyond the contribution
draft is intentionally outside this repository phase because the target journal
template has not been selected.
