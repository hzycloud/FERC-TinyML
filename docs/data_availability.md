# Data and code availability

## MotionSense

The frozen P15 software runs and STM32 replay use [MotionSense](https://github.com/mmalekzadeh/motion-sense), introduced by Malekzadeh et al. in [Mobile Sensor Data Anonymization, IoTDI 2019](https://doi.org/10.1145/3302505.3310068). The [MotionSense protocol](motionsense_protocol.md) and [dataset configuration](../configs/motionsense.yaml) give the archived repository revision, raw download URL and SHA-256, subject roles, channels, activity labels and windowing. The upstream MIT notice is [archived here](data_terms/MotionSense_LICENSE.txt). Check the upstream data-use terms before redistributing data.

The raw archive is expected at `data/raw/motionsense_A_DeviceMotion_data.zip`. Preparation writes `data/prepared/motionsense/` with the dataset manifest and window arrays. Subject roles remain disjoint and normalization uses training subjects only.

## Historical and auxiliary datasets

| Dataset | Source and download settings | Recorded terms |
| --- | --- | --- |
| UCI HAR | [UCI record](https://doi.org/10.24432/C54S4K), [configuration](../configs/uci_har.yaml) | UCI listing and original archive state different reuse terms. See the [archived README](data_terms/uci_README.txt). |
| WISDM (Fordham) | [configuration](../configs/wisdm.yaml) pointed to the original Fordham release when archived | The [release README](data_terms/wisdm_readme.txt) requests citation and README preservation. |
| WISDM Smartphone and Smartwatch | [UCI record](https://archive.ics.uci.edu/dataset/507/), [configuration](../configs/wisdm2019.yaml) | CC BY 4.0 recorded in the configuration. |
| PAMAP2 | [UCI record](https://doi.org/10.24432/C5NW2H), [configuration](../configs/pamap2.yaml) | [Archived terms](data_terms/PAMAP2_LICENSE.txt). |
| MHEALTH | [UCI record](https://doi.org/10.24432/C5TW22), [configuration](../configs/mhealth.yaml) | [Archived terms](data_terms/MHEALTH_LICENSE.txt). |
| HHAR | [UCI record](https://archive.ics.uci.edu/dataset/344/), [phone configuration](../configs/hhar_f0.yaml), [additional protocol](../configs/hhar_f1.yaml), [additional protocol](../configs/hhar_f2.yaml) | CC BY 4.0 recorded in the configurations. |
| Ku-HAR | [Mendeley Data record](https://data.mendeley.com/datasets/45f952y38r), [configuration](../configs/kuhar.yaml) | CC BY 4.0 recorded in the configuration. |
| HARTH | [Author data and code](https://github.com/ntnu-ai-lab/harth-ml-experiments), [configuration](../configs/harth.yaml) | MIT recorded for the pinned author repository. |
| HAR70+ | [UCI record](https://doi.org/10.24432/C5CW3D), [configuration](../configs/har70plus.yaml) | The archived analysis uses the author repository release. The UCI counterpart is separately identified in the configuration. |

The configurations are the source of record for expected paths, versions, SHA-256 values and preprocessing. The [source manifest](../reports/source_manifest.json) records early software and dataset sources. [Additional-dataset evidence](../reports/additional_datasets_evidence.json) records the broader ingestion audit.

## Study outputs

- The repository contains [software metrics](../reports/p15/software_metrics.csv), [device metrics](../reports/p15/device_metrics.csv), and [development-target matching results](../reports/p15/matching_complete.csv). The [final report](../reports/P15_Final_Report.md) describes the evidence scope and reported outcomes.
- The V4.3 replay bundle (`FERC_TinyML_V4_3_Replay_Evidence.zip`, SHA-256 `f213704961a2c6650a790d07b0192459b19f16d3de4ed591b09f4811fdb25dd9`) is a separate archive. It contains the saved device and host decision records, firmware metadata, Q15 calibration traces and figure source data. With an authorized copy, extract it and run `python verify_evidence.py` from its root. The [verifier source](../replay-evidence/verify_evidence.py) is included here.
- Participant recordings, prepared windows and golden input arrays, training checkpoints, device dumps and third-party full texts are stored or acquired separately. Artifact hashes authenticate files when available. The archive needs a separate access route before a manuscript can promise reviewer download.
