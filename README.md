cd ~/Desktop/whole-body-longitudinal-ct-melanoma-response-phenotyping

cat > README.md <<'EOF'
# Whole-body longitudinal CT response phenotyping in metastatic melanoma

This repository contains reproducible analysis code, lightweight derived outputs, and manuscript figure assets for the study:

**Whole-Body Longitudinal CT Signal Processing Reveals Target-Lesion Information Loss in Metastatic Melanoma Response Phenotyping**

## Overview

This project develops a computational framework for whole-body longitudinal CT response phenotyping in metastatic melanoma. The workflow constructs a lesion-level longitudinal response matrix, derives patient-level monitoring states, quantifies target-lesion-restricted information loss, evaluates an automated RECIST-like internal comparator, validates the automated measurement component on an independent RECIST-annotated CT dataset, evaluates baseline-only set models as a limited-signal analysis, and implements attention multiple instance learning for interpretable lesion-level aggregation.

The central purpose of this repository is reproducibility and auditability. The repository does not redistribute raw medical imaging data. Instead, it provides sequential analysis scripts, lightweight derived outputs, manuscript figures, and supplementary figure assets needed to reproduce the reported computational analyses after obtaining the public datasets from their original sources.

## Repository contents

- `scripts/`: sequential analysis scripts used to generate the study outputs.
- `results/`: lightweight derived CSV, TXT, and JSON outputs used for figures and manuscript reporting.
- `results/longitudinal/`: lesion-level and patient-level longitudinal response matrix outputs.
- `results/longitudinal_mil/`: attention MIL outputs, patient-level monitoring summaries, and target-versus-whole-body discordance analyses.
- `results/validation/`: frozen internal holdout and RECIST-like internal validation outputs.
- `results/external_validation/`: HCUCH external technical validation outputs.
- `results/sensitivity/`: threshold sensitivity outputs for target-lesion information-loss robustness analysis.
- `figures/main/`: main manuscript figures.
- `figures/supplementary/`: supplementary manuscript figures.
- `graphical_abstract/`: graphical abstract files intended for separate journal submission.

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
- DICOM files,
- compressed dataset archives,
- private cluster logs,
- authentication tokens,
- SSH keys,
- passwords or credentials,
- local virtual environments,
- large model checkpoints,
- full raw dataset copies.

These exclusions are intentional and are meant to avoid redistributing large public imaging resources, prevent accidental exposure of local computational infrastructure, and preserve secure reproducibility practices.

## Reproducibility

The scripts are organized sequentially to support auditability. Derived CSV/TXT/JSON outputs are included only when lightweight and non-sensitive. Absolute cluster paths in generated outputs were replaced with `<PROJECT_ROOT>` and `<USER_HOME>` placeholders where possible.

The analysis pipeline includes:

1. dataset audit and cohort construction;
2. baseline-only lesion and patient-level modeling;
3. longitudinal lesion-response matrix construction;
4. patient-level monitoring-state derivation;
5. target-lesion-restricted versus whole-body information-loss analysis;
6. frozen patient-level internal holdout robustness analysis;
7. automated RECIST-like internal comparison;
8. external technical validation of the automated diameter module on HCUCH;
9. attention MIL aggregation and attention-weight interpretation;
10. threshold sensitivity analysis of target-lesion information loss.

## Threshold sensitivity analysis

The threshold sensitivity analysis is provided in:

- `scripts/33_threshold_sensitivity_information_loss.py`
- `results/sensitivity/33_threshold_sensitivity_information_loss.csv`
- `figures/supplementary/FigureS4_threshold_sensitivity.png`

This analysis evaluates whether the target-lesion information-loss pattern is robust to alternative heuristic volumetric thresholds used to define persistent decreasing and persistent increasing lesion phenotypes.

The manuscript and Supplementary Figure S4 report the following sensitivity metrics:

- target-versus-whole-body state discordance;
- missed whole-body mixed response;
- missed new-lesion signal.

Additional columns in the sensitivity CSV are retained for auditability but are not used as manuscript sensitivity endpoints when their operational definitions differ from the primary information-loss analysis.

## Notes on interpretation

The RECIST-like module is an automated computational surrogate for internal comparison and should not be interpreted as official clinical RECIST assessment.

The HCUCH analysis supports external technical validation of the automated diameter measurement component. It does not constitute external clinical validation of melanoma response phenotyping.

The attention MIL module should be interpreted as an interpretable lesion-bag aggregation component for longitudinally derived patient-level endpoints. It should not be interpreted as prospective baseline-only prediction.

Baseline-only models are included as a negative or limited-signal analysis. Their purpose is to show that baseline lesion context alone was insufficient for reliable patient-level mixed-response forecasting in this cohort.

## Citation

Please cite the original datasets and the manuscript associated with this repository.

Dataset citations to include in any reuse:

- Longitudinal-CT metastatic melanoma dataset.
- HCUCH RECIST/Segmentation dataset.

## License

A license should be selected before public release. Suggested options are MIT for code and CC-BY-4.0 for figures/documentation, subject to co-author approval.
EOF
