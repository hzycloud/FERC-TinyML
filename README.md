# FERC-TinyML

FERC-TinyML implements failure-aware early-exit routing and risk-calibrated selective inference for resource-constrained microcontrollers. The final policy learns when further INT8 inference improves the utility of the label returned to an application. It bounds the inference depth by a conventional early-exit policy and applies a calibrated Q15 acceptance gate to the result.

## Repository contents

| Directory | Contents |
| --- | --- |
| `src/ferc_tinyml/` | HAR data preparation, INT8 training and export, routing, calibration and evaluation |
| `configs/` | Dataset sources, subject roles and study settings |
| `firmware/stm32f103/` | STM32F103 firmware, host parity code and diagnostics |
| `scripts/`, `tests/` | Experiment, analysis, export and test entry points |
| `reports/p15/` | Frozen P15 metadata and aggregate software, device and matching results |
| `replay-evidence/`, `FERC_Figure_Data_Package/documentation/` | Verification and figure-data extraction utilities that consume a separate evidence bundle or experiment archive |

## Setup

The experiment environment used Python 3.13.15 with the dependencies in [requirements.lock](requirements.lock). Run these commands from the repository root using PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.lock
.\.venv\Scripts\python -m pip install --no-deps -e .
.\.venv\Scripts\python -m ferc_tinyml.cli --help
.\.venv\Scripts\python -m pytest -q tests/test_data.py tests/test_expanded_data.py tests/test_cic.py tests/test_p15_routing.py
```

To prepare the primary workload, run `.\.venv\Scripts\python -m ferc_tinyml.cli data prepare --dataset motionsense --config configs/motionsense.yaml`. Preparation uses the configured source hash and subject roles. See [Data availability](docs/data_availability.md) for all dataset sources, terms and expected paths.

## Reproducing the frozen evaluation

- Start with the [P15 protocol](docs/P15_PreRegistered_Protocol.md), [matched ablation](reports/P15_Matched_Ablation.md) and [STM32 validation](reports/P15_STM32_Validation.md). The five-seed software evaluation and the seed-42 physical replay are separate protocols. The replay uses one board and an evaluation cohort examined during development.
- [Reproduction notes](docs/reproducibility.md) describe the training and export chain. Historical commands assume their original data and run directories. The source snapshot does not supply all historical inputs, trained checkpoints or hardware captures.
- The committed firmware includes C sources and compact parameter arrays. Export the required reference vectors from the matching local INT8 run before the historical firmware build. See the [export entry point](scripts/export_complete_firmware.py) and [build script](scripts/build_firmware.ps1). The [P15 archive map](reports/p15/Archive_Readme.md) identifies the separate build and replay records.
- The legacy P12 firmware parity tests need the original golden input fixture. The P14 study preparation tests need the original build record and its bound replay inputs. These checks require separately acquired local archives.
- The figure QA scripts accept `FERC_FIGURE_QA_DIR` for the external `audit_panel_alignment.py` and `audit_pdf_text.py` utilities. These and the editorial inputs are separate from the inference and data workflow.

The frozen source revision for this snapshot is `2aedc065223e86bb54f947b777385fffd5f545ef`. The publication snapshot also includes two later manuscript analysis scripts, four sets of archival utilities (source acquisition, serial diagnostics, figure data and replay verification) and release documentation. The [freeze record](reports/p15/final_freeze.json) retains original artifact hashes and study boundaries. Earlier research work is preserved in the original project archive.

## Terms and citation

Dataset and third-party source terms are recorded in [Data availability](docs/data_availability.md) and the [source manifest](reports/source_manifest.json). No general redistribution license is declared for the project source snapshot. The datasets and third-party projects retain their own terms.
