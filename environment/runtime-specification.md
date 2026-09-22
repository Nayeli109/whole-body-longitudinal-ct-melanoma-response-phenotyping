# Computational runtime specification

This repository documents two computational runtimes used in the study.

## 1. Statistical and validation runtime

The statistical, information-theoretic, robustness, and technical-validation
analyses were executed in a Python virtual environment (`longct_env`).

Frozen environment audit:

- Python: 3.11.14
- pip: 25.3
- Environment snapshot date: 2026-09-21
- Exact package versions: `environment/requirements-frozen.txt`

The frozen environment contains 22 Python packages and no local-path,
editable, `file://`, or Git-based dependencies.

Representative analyses using this environment include the information-theory
audit, cardinality-matched random-subset null analysis, corrected HCUCH
agreement analysis, propagated measurement-bias analyses, and related
statistical validation scripts.

## 2. Attention-MIL and baseline-set runtime

The longitudinal Attention-MIL and baseline-only set-model analyses were
executed through the CEDIA HPC module named:

`pytorch/2.2`

The original SLURM execution records document:

### Longitudinal Attention-MIL

- SLURM job: 19597
- Execution date: 2026-07-29
- Compute host: `compute-0-1.hpc.cedia.edu.ec`
- Partition: CPU
- Python executable: `/sw/apps/pytorch/2.2/bin/python`
- Python version: 3.11.14

### Baseline-only set models

- SLURM job: 19602
- Execution date: 2026-07-29
- Compute host: `compute-0-1.hpc.cedia.edu.ec`
- Partition: CPU
- Python executable: `/sw/apps/pytorch/2.2/bin/python`
- Python version: 3.11.14

The corresponding Python scripts depend only on the Python standard library,
NumPy, and PyTorch.

The original SLURM logs did not record the exact historical values of
`torch.__version__` or `numpy.__version__`. Therefore, exact historical package
versions for those two dependencies are not inferred retrospectively.

## 3. Current audit of the HPC PyTorch module

A reproducibility audit performed on 2026-09-21 on a CEDIA CPU compute node
showed that the module currently named `pytorch/2.2` resolves to:

- Python: 3.11.14
- PyTorch: 2.10.0+cu128
- torchvision: 0.25.0
- NumPy: 2.4.3
- PyTorch CUDA build: 12.8
- cuDNN: 9.10.2
- GLIBC: 2.31
- CUDA available on the audited CPU node: false

The complete audit output is preserved in:

`environment/pytorch-module-audit-20260921.txt`

Because HPC module contents can change while retaining the same administrative
module name, the 2026-09-21 package versions are documented as the current
audited state and are not asserted to be the exact package versions present
during the original 2026-07-29 model runs.

## 4. Reproducibility interpretation

The statistical and validation environment is preserved with exact pinned
Python package versions.

For the Attention-MIL and baseline-set analyses, the original source code,
random seeds, hyperparameters, cross-validation logic, endpoint definitions,
and SLURM runtime identity are preserved. The exact historical PyTorch and
NumPy package versions were not logged at execution time; this limitation is
reported explicitly rather than reconstructed retrospectively.
