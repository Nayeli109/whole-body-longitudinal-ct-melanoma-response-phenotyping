# Whole-body longitudinal CT response phenotyping in metastatic melanoma

This repository contains reproducible analysis code, lightweight derived outputs, and manuscript figure assets for the study:

**Whole-Body Longitudinal CT Signal Processing Reveals Target-Lesion Information Loss in Metastatic Melanoma Response Phenotyping**

## Overview

This project develops a computational framework for whole-body longitudinal CT response phenotyping in metastatic melanoma. The workflow constructs a lesion-level longitudinal response matrix, derives patient-level monitoring states, quantifies target-lesion-restricted information loss, evaluates an automated RECIST-like internal comparator, validates the automated measurement component on an independent RECIST-annotated CT dataset, and implements attention multiple instance learning for interpretable lesion-level aggregation.

## Repository contents

- `scripts/`: analysis scripts used to generate the study outputs.
- `results/`: lightweight derived CSV, TXT, and JSON outputs used for figures and manuscript reporting.
- `figures/main/`: main manuscript figures.
- `figures/supplementary/`: supplementary manuscript figures.
- `graphical_abstract/`: graphical abstract files intended for separate journal submission.
- `docs/`: additional documentation.

## Data availability

Raw imaging data are not redistributed in this repository.

The primary analysis uses the public Longitudinal-CT metastatic melanoma dataset. External technical validation uses the public HCUCH RECIST/Segmentation dataset. Users should download the raw datasets from the original data providers and cite the corresponding dataset papers.

Expected local data layout after download:

- `data/external/Longitudinal_CT_v2/`
- `data/external/HCUCH_RECIST/`

## What is intentionally excluded

This repository intentionally excludes:

- raw CT images,
- segmentation masks,
- NIfTI files,
- compressed dataset archives,
- private cluster logs,
- authentication tokens,
- SSH keys,
- large model checkpoints,
- local virtual environments.

## Reproducibility

The scripts are organized sequentially to support auditability. Derived CSV/TXT/JSON outputs are included only when lightweight and non-sensitive. Absolute cluster paths in generated outputs were replaced with `<PROJECT_ROOT>` and `<USER_HOME>` placeholders where possible.

## Notes on interpretation

The RECIST-like module is an automated computational surrogate for internal comparison and should not be interpreted as official clinical RECIST assessment. The HCUCH analysis supports external technical validation of the automated measurement component, not external clinical validation of melanoma response phenotyping.

## Citation

Please cite the original datasets and the manuscript associated with this repository.

## License

A license should be selected before public release. Suggested options are MIT for code and CC-BY-4.0 for figures/documentation, subject to co-author approval.
