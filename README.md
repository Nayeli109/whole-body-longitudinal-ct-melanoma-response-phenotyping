# Whole-body longitudinal CT response phenotyping in metastatic melanoma

This repository contains reproducible analysis code, lightweight derived outputs, and figure assets associated with the study:

**Whole-Body Longitudinal CT Signal Processing Quantifies Target-Lesion Information Loss in Metastatic Melanoma Response Phenotyping**

## Scope

This project investigates whole-body longitudinal CT response phenotyping in metastatic melanoma as a signal-processing and information-representation problem.

The workflow:

1. constructs a lesion-level longitudinal response matrix;
2. derives whole-body patient-level monitoring states;
3. compares target-lesion-restricted summaries with whole-body representations;
4. quantifies representational uncertainty using information-theoretic measures;
5. evaluates cardinality-matched random lesion subsets as a null model;
6. evaluates a RECIST-like target-restricted computational comparator;
7. performs independent technical validation of automated diameter measurements using the HCUCH dataset;
8. evaluates baseline-only set models as a negative/limited-signal control;
9. applies gated-attention multiple-instance learning for retrospective longitudinal aggregation and lesion-level attribution.

The repository is intended for reproducibility and methodological auditability.

It does not redistribute raw medical imaging data.

---

## Primary cohort

The clean longitudinal cohort contains:

- 4,439 lesion records;
- 298 patients;
- 285 patients evaluable for target-versus-whole-body comparison;
- a frozen split of 208 development and 90 locked-test patients;
- 200 development and 85 locked-test patients with at least one target lesion.

---

## Main representational findings

Target-lesion-restricted monitoring differed from the whole-body monitoring-state representation in:

- 151/285 patients overall (53.0%);
- 105/200 development patients (52.5%);
- 46/85 locked-test patients (54.1%).

Missed whole-body mixed response occurred in:

- 103/285 overall (36.1%);
- 63/200 development patients (31.5%);
- 40/85 locked-test patients (47.1%).

The new-lesion component was explicitly decomposed as a structural/definitional contribution:

- 56/285 patients (19.6%) were discordant because newly appearing lesions are absent from a baseline-defined target set.

Accordingly, total state discordance can be decomposed as:

53.0% total discordance
= 19.6% structural/definitional component
+ 33.3% empirical non-new-lesion discordance.

The 19.6% new-lesion component should not be interpreted as an independent empirical robustness result.

---

## Information-theoretic analysis

Discrete target-restricted and whole-body monitoring states were analyzed using Shannon entropy, conditional entropy, mutual information, normalized mutual information, Cohen's kappa, and patient-level bootstrap confidence intervals.

For the full target-evaluable cohort:

- H(W) = 2.194 bits;
- H(W|T) = 1.444 bits;
- I(T;W) = 0.750 bits;
- information-retention ratio = 0.342;
- normalized residual uncertainty = 0.658;
- normalized mutual information = 0.375;
- Cohen's kappa = 0.342.

These quantities refer only to the discrete monitoring-state representation used in this study.

They must not be interpreted as percentages of total clinical information retained or lost.

Primary outputs:

- `scripts/34_information_theory_audit.py`
- `results/information_theory/`

---

## Cardinality-matched random-subset null analysis

The observed target-lesion representation was compared with random baseline-observable lesion subsets matched exactly to the number of target lesions available for each patient.

The final null analysis used 10,000 permutations.

For the full cohort:

- observed discordance = 0.5298;
- null mean discordance = 0.5364;
- empirical upper-tail p = 0.6721;

and:

- observed information retention = 0.3419;
- null mean information retention = 0.2982;
- pre-specified lower-tail p = 0.9725.

The observed target-restricted representation therefore did not show evidence of greater information loss than expected from a cardinality-matched random-subset representation.

The main interpretation is consequently one of information compression/cardinality rather than evidence that target identity itself uniquely drives the observed loss.

Primary outputs:

- `scripts/36_random_target_subset_null.py`
- `results/random_subset_null/`

---

## Structural versus empirical discordance

The target-versus-whole-body state discordance was decomposed into:

- structural/definitional discordance due to newly appearing lesions; and
- empirical discordance among non-new-lesion components.

Primary outputs:

- `scripts/37_definitional_empirical_decomposition.py`
- `results/definitional_decomposition/`

---

## Threshold sensitivity

Persistent-decrease and persistent-increase lesion phenotypes use heuristic volumetric cut points.

Across the tested threshold grid, target-versus-whole-body state discordance ranged from approximately 51.9% to 53.7%.

Mixed-response and new-lesion quantities are not treated as threshold-robustness findings because they are invariant by construction with respect to those volumetric cut points.

Primary output:

- `scripts/33_threshold_sensitivity_information_loss.py`
- `results/sensitivity/`

---

## RECIST-like computational comparator

The RECIST-like module is a target-lesion-restricted computational comparator.

It is not an implementation of complete clinical RECIST 1.1 adjudication.

The analysis is therefore intended to examine computational representation and robustness, not to test or invalidate the clinical validity of RECIST 1.1.

---

## HCUCH external technical validation

The HCUCH analysis provides independent technical validation of the automated diameter-measurement component.

The final corrected audit accounts for lesion-specific measurement-axis rules, including minor-axis measurement for adenopathy.

For 82 measurement pairs from 18 patients:

- Lin's concordance correlation coefficient: 0.905;
- absolute-agreement ICC: 0.906;
- Pearson correlation: 0.917;
- Spearman correlation: 0.960;
- mean signed bias: +2.68 mm;
- MAE: 5.41 mm;
- RMSE: 9.00 mm;
- Bland-Altman limits of agreement: -14.27 to +19.62 mm.

Patient-cluster bootstrap uncertainty is reported in the corresponding result files.

The audit also evaluates:

- tumor-like versus adenopathy measurements;
- error heteroscedasticity with lesion size;
- lesion-size tertiles.

These results support technical measurement validity only.

They do not constitute external clinical validation of melanoma response phenotyping.

Final HCUCH outputs:

- `scripts/40_hcuch_corrected_agreement_audit.py`
- `scripts/41_hcuch_heteroscedasticity_figure.py`
- `results/external_validation/hcuch_recist/40_*`

Files prefixed with `28_` are retained as earlier pipeline outputs for provenance and should not be interpreted as the final corrected HCUCH agreement analysis.

---

## HCUCH-informed bias propagation

The corrected HCUCH bias distribution was propagated into the internal RECIST-like comparator.

Two analyses are provided:

### Support-restricted primary analysis

Bias correction is applied only when internal automated diameters fall within the observed HCUCH measurement-support range.

Primary outputs:

- `scripts/42_hcuch_corrected_bias_support_restricted.py`
- `results/validation/hcuch_bias_corrected_support_restricted/`

### Global extrapolative stress analysis

A secondary stress analysis applies the corrected bias distribution more broadly outside the directly observed HCUCH support.

This analysis is explicitly considered extrapolative.

Primary outputs:

- `scripts/43_hcuch_corrected_global_bias_stress.py`
- `results/validation/hcuch_bias_corrected_global_stress/`

The bias-propagation analyses show modest changes in RECIST-like discordance estimates and do not eliminate the observed target-versus-whole-body differences.

---

## Development versus locked-test audit

Development and locked-test results are reported separately.

Overall state discordance was similar across splits, whereas missed mixed response differed more substantially between development and locked-test subsets.

Because the full cohort contains both subsets, full-cohort and locked-test estimates are not interpreted as independent replications.

Primary outputs:

- `scripts/44_b4_development_locked_audit.py`
- `results/validation/b4_development_locked/`

---

## Attention MIL

The implemented longitudinal MIL architecture uses gated attention:

tanh(Vh) * sigmoid(Uh)

followed by softmax-normalized lesion weights and patient-level aggregation.

Training uses:

- five outer patient-level folds;
- stratified 20% inner validation within each outer training set;
- preprocessing fitted only on inner-training patients;
- AdamW;
- learning rate 1e-3;
- weight decay 1e-4;
- hidden dimension 128;
- dropout 0.25;
- maximum 300 epochs;
- early-stopping patience 45;
- gradient clipping at 2.0;
- class weighting from inner-training labels;
- seed 2026.

The best checkpoint is selected using inner-validation AUROC.

Classification thresholds are selected using inner-validation balanced accuracy on a grid from 0.05 to 0.95 with step 0.005.

Outer-fold predictions are combined into one out-of-fold prediction per patient across all 298 patients.

The MIL results should be interpreted as retrospective longitudinal aggregation and lesion-level attribution, not as prospective clinical prediction.

Primary implementation:

- `scripts/19_train_patient_attention_mil_longitudinal.py`

---

## MIL endpoint-determinism audit

A deterministic audit was performed because the longitudinal MIL inputs contain variables that are proximal to the definitions of the derived endpoints.

For mixed response, a rule based only on `followup_present` reproduced the endpoint exactly:

- 298/298 patients;
- balanced accuracy = 1.000.

For incident/progression, a rule constructed from lesion-presence and longitudinal volume features reproduced:

- 294/298 patient labels;
- balanced accuracy = 0.990.

All four mismatches occurred in patients containing merging lesions, where naive row-wise aggregation can duplicate follow-up volume.

These findings indicate endpoint-definitional circularity in the longitudinal representation without evidence of outer-test leakage.

Accordingly, high MIL discrimination is interpreted as learned aggregation fidelity within an already longitudinally encoded representation, not independent discovery or prospective prediction.

Primary outputs:

- `scripts/45_mil_endpoint_determinism_audit.py`
- `results/validation/mil_endpoint_determinism/`

---

## Scan interval limitation

Baseline-to-follow-up acquisition interval was not available in the accessible longitudinal cohort metadata.

It therefore could not be quantified or incorporated as a temporal stratification variable.

Variation in inter-scan interval remains a potential unmeasured source of heterogeneity in longitudinal volumetric change.

---

## Repository structure

- `scripts/`
  Analysis and validation scripts.

- `results/longitudinal/`
  Lesion-level and patient-level longitudinal response matrices.

- `results/longitudinal_mil/`
  MIL, attention, monitoring-state, and target-versus-whole-body outputs.

- `results/information_theory/`
  Final information-theoretic audit.

- `results/random_subset_null/`
  Final 10,000-permutation cardinality-matched null analysis.

- `results/definitional_decomposition/`
  Structural versus empirical discordance decomposition.

- `results/validation/`
  Frozen holdout, RECIST-like, bias-propagation, development/locked, and MIL determinism audits.

- `results/external_validation/`
  HCUCH technical measurement-validation outputs.

- `figures/main/`
  Main figure assets.

- `figures/supplementary/`
  Supplementary figure assets.

- `graphical_abstract/`
  Graphical abstract assets.

---

## Data availability

Raw medical imaging data are not redistributed in this repository.

The primary analysis uses the public Longitudinal-CT metastatic melanoma dataset.

External technical validation uses the public HCUCH RECIST/Segmentation dataset.

Users should obtain the original imaging datasets directly from their source providers and cite the corresponding dataset publications.

Expected local layout:

- `data/external/Longitudinal_CT_v2/`
- `data/external/HCUCH_RECIST/`

---

## Intentionally excluded material

The repository intentionally excludes:

- raw CT images;
- DICOM files;
- NIfTI files;
- complete segmentation masks;
- raw dataset archives;
- private cluster logs;
- authentication tokens;
- SSH keys;
- passwords and credentials;
- local virtual environments;
- large model checkpoints;
- full raw dataset copies;
- intermediate bootstrap replicate files that can be regenerated from frozen scripts and configuration.

---

## Reproducibility status

The analyses prefixed with `34`, `36`, `37`, `40`, `42`, `43`, `44`, and `45` correspond to the final revision audit performed before manuscript integration.

Intermediate scripts and historical outputs may be retained locally for provenance but are not part of the final inferential result set unless explicitly identified above.

A submission-specific repository release/tag will be created once the manuscript, figures, and numerical reporting have been frozen.

---

## Publication

The article citation and DOI will be added upon publication.

The manuscript itself is intentionally not versioned in this repository during editorial revision.

---

## Citation

Users of this repository should cite:

1. the original Longitudinal-CT dataset publication;
2. the original HCUCH dataset publication; and
3. the associated study article once published.

---

## License

A final software/documentation license should be selected before archival release, subject to co-author approval.
