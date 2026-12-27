# Pooled calibration travels, individual countries may not: leave-one-country-out and leave-one-lineage-out validation of genomic tuberculosis drug-resistance prediction

**Author:** Mansour Ahmed Mansour (independent researcher, Zagazig, Egypt) — ORCID [0009-0005-6410-7020](https://orcid.org/0009-0005-6410-7020)

**Preregistration:** https://osf.io/782jx — DOI [10.17605/OSF.IO/782JX](https://doi.org/10.17605/OSF.IO/782JX) (public 27 December 2026, before any model was trained or performance computed). The preregistered title stated the hypothesis ("Discrimination travels, calibration does not…"); the pooled data did not support it, so the manuscript title was corrected to state the finding. Hypotheses, drugs, splits, metrics and the success gate were frozen and unchanged.

> **Repository:** https://github.com/MansourAhmedMansour/tb-calibration-validation

## Summary

We tested whether predicted probabilities from a genomic tuberculosis drug-resistance pipeline remain calibrated when the model is applied to a country or lineage excluded from training. Using CRyPTIC release v3.4.1 (UKMYC single-assay population, n = 15,121), an L2-penalised logistic regression (C = 1.0) on WHO catalogue (2nd edition, 2023) group 1/2 mutation features was trained only on training folds for five primary drugs (isoniazid, rifampicin, ethambutol, levofloxacin, ethionamide) and applied frozen to each held-out country (leave-one-country-out) and lineage (leave-one-lineage-out).

The preregistered calibration-failure gate was **not met for any drug (0/5)**: pooled leave-one-country-out calibration slopes were 0.965–1.042 and intercepts −0.030 to +0.253, all inside the acceptable ranges, while AUROC fell modestly versus random splitting (drops 0.011–0.036). Lineage-held-out results were similar. However, expected calibration error worsened under country shift (0.019–0.048 vs 0.006–0.012 random), and individual held-out countries could be badly miscalibrated while the pooled estimate looked fine. Local recalibration with ≤200 labelled isolates met its preregistered slope criterion for all five drugs, but pooled slopes were already in range, so this shows verification capacity rather than repair of a pooled failure. CRyPTIC is resistance-enriched: calibration here is within that sampling frame under shift, not calibration to clinical prevalence.

## Data source (not included)

Raw data are **not** redistributed in this repository.

- **CRyPTIC Consortium release v3.4.1** — Zenodo record 22128395, DOI [10.5281/zenodo.22128395](https://doi.org/10.5281/zenodo.22128395), CC-BY 4.0. Download from Zenodo.
- **WHO mutation catalogue, 2nd edition (2023)** — https://www.who.int/publications/i/item/9789240082410 ; machine-readable files at https://github.com/GTB-tbsequencing/mutation-catalogue-2023 (CC BY-NC-SA 3.0 IGO; exact pinned commit and file SHA-256 hashes are recorded in `DEVIATIONS.md`).

## Repository contents

```
scripts/
  01_build_features.py   Build isolate table + WHO catalogue mutation features
  02_analysis.py         Primary LOCO / lineage / random-split analysis,
                         recalibration simulation, figures, gate verdicts
  03_sensitivity.py      Pre-specified sensitivity + grade-mapping arms
results/
  pooled_metrics.csv             Pooled calibration/discrimination by drug & split
  per_fold_metrics.csv           Per-country and per-lineage fold metrics
  pooled_predictions.csv         Isolate-level held-out predictions (derived)
  recalibration_draws.csv        Recalibration simulation draws
  recalibration_summary.csv      Recalibration medians/IQRs by country/drug/size
  recalibration_gate.csv         H3 gate summary by drug/method/size
  sensitivity_pooled.csv         HIGH-only, MIC=4-excluded, all-DST results
  grade_arm_pooled.csv           WHO grade-mapping secondary arm
  catalogue_matching_primary.csv Catalogue variant matching counts
  gates.json                     Frozen gate verdicts (H1 fail 0/5; H3 met)
figures/
  calibration_country.png   Pooled calibration plots, leave-one-country-out
  calibration_lineage.png   Pooled calibration plots, leave-one-lineage-out
  calibration_random.png    Random-split comparator calibration plots
  forest_calibration.png    Forest plot of pooled slope/intercept vs frozen ranges
DEVIATIONS.md               Dated deviations / operationalisations log
```

## How to reproduce

Environment used: Python 3.12.3, scikit-learn 1.10.0, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, PyArrow 17.0.0.

1. Download CRyPTIC v3.4.1 from Zenodo (DOI above) and the WHO catalogue 2nd-edition master file + genomic-coordinates VCF from the GTB-tbsequencing repository (pinned commit/hashes in `DEVIATIONS.md`).
2. Arrange inputs to match the paths expected by the scripts. As run, the layout was an `analysis/` directory containing `scripts/`, `data/`, `results/`, `figures/`, with CRyPTIC tables in a sibling `gate0/data_v341/` directory (`GENOMES.parquet`, `DST_SAMPLES.parquet`, `UKMYC_PHENOTYPES.parquet`, `DST_MEASUREMENTS.parquet`) and WHO catalogue files plus the CRyPTIC mutations table in `analysis/data/`. **Note:** the scripts in this pack retain those original relative paths; adjust `BASE`/`GATE0`/`DATA` at the top of `01_build_features.py` if your layout differs. This pack contains scripts, derived results and figures only — no raw CRyPTIC or WHO catalogue data.
3. Run, in order:
   ```bash
   python scripts/01_build_features.py
   python scripts/02_analysis.py
   python scripts/03_sensitivity.py
   ```
   Script 01 asserts the primary population size (n = 15,121) as a sanity check. Script 02 writes pooled/per-fold metrics, predictions, recalibration outputs, figures and `gates.json`. Script 03 writes the sensitivity and grade-arm tables.
4. Compare `results/gates.json`: expected verdicts are H1 calibration-failure gate **false (0/5 drugs)** and H3 recalibration gate **true (all five drugs)**.

## Declarations

- Gate 0 feasibility audit (sample/country/lineage/resistant-susceptible counts only; no model trained, no performance computed) preceded preregistration.
- WHO catalogue / CRyPTIC isolate overlap is real but not publicly quantified; no overlap percentage is claimed. Coefficients were estimated only on training folds; feature selection inherits catalogue derivation.
- Country and lineage are strongly confounded; neither split isolates a pure effect. "Country" mixes origin and collection site as supplied.
- Pyrazinamide, bedaquiline, delamanid and linezolid were excluded from primary claims for preregistered feasibility reasons and were not reinstated.
- Deviations/operationalisations are logged in `DEVIATIONS.md`.

## Licence / citation

Analysis code and derived results are released under the MIT Licence (see `LICENSE`). Input data remain under their original licences (CRyPTIC CC-BY 4.0; WHO catalogue CC BY-NC-SA 3.0 IGO). Please cite the CRyPTIC release DOI, the WHO catalogue, and the OSF preregistration DOI above.
