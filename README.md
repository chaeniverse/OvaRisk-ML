# OvaRisk-ML

Machine-learning framework for individualized ovarian cancer risk prediction from clinico-genetic data.

This repository accompanies the study *"Artificial intelligence-based prediction of ovarian cancer using clinico-genetic data: a multicentre development and external comparison study."* OvaRisk-ML integrates routinely collected clinical variables and genetic (BRCA1/2) information from a large multicentre Korean cohort to stratify individuals into high- and non-high-risk groups and to estimate personalized ovarian cancer risk. Model predictions are made interpretable with SHAP and are externally benchmarked against the established CanRisk (BOADICEA) model.

- **Interactive web app:** https://pipetapp.com/project/ovarian_risk
- **Status:** Under review

> **Reproducibility.** The clinical data cannot be shared publicly (sensitive human-subject data; see [Data availability](#data-availability)). This repository instead provides the full analytical pipeline and a version-pinned environment so that the reported results are transparent and independently verifiable.

## Overview

Ovarian cancer carries high mortality, and conventional risk assessment relies mainly on genetic factors and scoring models that poorly capture interactions among risk factors. OvaRisk-ML addresses this by combining clinical and genetic data in a machine-learning model that provides individualized risk stratification with real-world clinical applicability.

- **Data source:** Catholic Data Warehouse (CDW) electronic medical records (EMR) from seven hospitals of The Catholic University of Korea, 2011–2021.
- **Cohort:** 9,486 individuals
- **Task:** Binary classification of ovarian cancer, modeled separately for a high-risk and a non-high-risk group.
- **Best model:** CatBoost — accuracy 80.8%, AUROC 82.8% (mean over 30 iterations of 10-fold stratified cross-validation).


## Web application

An interactive version of OvaRisk-ML is hosted at **https://pipetapp.com/project/ovarian_risk** (built with Python Shiny). No installation is required — it runs in any modern web browser.

**How to use**

1. Open the app and select the applicable module — **High-risk** or **Non-high-risk** — according to the patient's risk category.
2. Enter the patient-specific inputs shown on the form: age, BRCA1/2 mutation status, personal cancer history, family history of cancer, and the remaining clinical risk factors.
3. Submit to generate the results. The app returns:
   - the adjusted (prevalence-calibrated) probability of ovarian cancer,
   - the predicted risk-group classification,
   - the estimated lifetime risk, and
   - a cumulative-incidence plot of lifetime risk across age.

The tool is intended to support, not replace, clinical judgment and is freely available for non-commercial research and educational use.


## Repository structure

```
OvaRisk-ML
 ├── data                 # data loaders
 │    ├── Dataset.py       # bulk-load the 30 train/test splits (all / hr / nonhr)
 │    └── data_prep.py     # per-replication loader (BRCACC recoding + AGE standardization)
 ├── src                  # modeling source
 │    ├── model.py         # per-model estimator definitions (registry)
 │    ├── train.py         # tuning (Hyperopt TPE) → refit → save models
 │    └── run_shap.py      # per-replication SHAP export
 ├── scripts              # evaluation, CanRisk validation, figures
 │    ├── evaluate_models.py        # load trained models → metrics + ROC
 │    ├── figure4_ci_plot.py        # cumulative-incidence plot + CanRisk band
 │    ├── s9_pedigree.py            # CanRisk pedigree builder (S9 Table)
 │    ├── s8_canrisk_validation.py  # CanRisk agreement stats (S8 Table)
 │    └── canrisk_api.R             # CanRisk (BOADICEA) API caller
 ├── search_spaces.py     # Hyperopt search space per model
 ├── notebooks            # feature selection, sensitivity, SHAP notebooks
 ├── results              # generated metrics and figures
 └── ...                  # requirements.txt, pyproject.toml, Dockerfile
```

## Environment setup

**Option A — pip (Python 3.8.5, pinned / reproducible)**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Option B — Docker**
```bash
docker build -t ovarisk-ml .
docker run -it --rm -p 8888:8888 -v "$PWD":/work ovarisk-ml
```

## Modeling

Train a model — tuning (Hyperopt TPE, `max_evals = 30`) over 10-fold stratified CV,
refitting, and repeating over 30 replications:

```bash
python src/train.py --model LR --group hr
```

Load the trained models and produce the model results (metrics + ROC):

```bash
python scripts/evaluate_models.py --model LR --save_dir "<output_dir>"
```

`--model` is one of `LR`, `RF`, `XGB`, `Catboost`, `MLP`; `--group` is `all`, `hr`, or `nonhr`.

## Variables

Variables used in the analysis (codes as in the analysis datasets and model files):

| Code | Meaning | Used in |
|---|---|---|
| `label` | Outcome: ovarian cancer (ovarian, fallopian tube, or primary peritoneal cancer; 1 = yes, 0 = no) | All models |
| `FAMILY_HISTORY` | Risk stratum (1 = high-risk, 0 = non-high-risk); used to split the cohort, not as a predictor | — |
| `AGE` | Age (years; z-score standardized with training-set statistics) | Whole cohort, high-risk, non-high-risk |
| `MP_OXC` | Menopausal status (1 = postmenopausal) | Whole cohort, high-risk, non-high-risk |
| `FHXNG` | Family history of ovarian, breast, or pancreatic cancer | Whole cohort, high-risk |
| `BMIG` | Body mass index ≥ 23 kg/m² | Whole cohort, high-risk |
| `DMC` | Diabetes mellitus | Whole cohort, non-high-risk |
| `PHX_CAC` | Personal history of cancer other than ovarian, breast, or pancreatic cancer | Whole cohort, non-high-risk |
| `DELI_OXC_2GROUP` | Pregnancy experience (childbirth or miscarriage) | Whole cohort, non-high-risk |
| `FHX_OXC` | Family history of cancer other than ovarian, breast, or pancreatic cancer | Whole cohort, non-high-risk |
| `BRCACC_1`, `BRCACC_2` | *BRCA1/2* status (dummy variables; reference = not tested or result unavailable) | Whole cohort, high-risk, non-high-risk |

High-risk stratum: family history of ovarian, breast, or pancreatic cancer; breast cancer diagnosed at < 40 years of age; or a history of pancreatic cancer. Detailed definitions are given in the Materials and methods of the manuscript.

## Model & hyperparameter summary

- **Algorithms:** logistic regression, random forest, gradient boosting (XGBoost), CatBoost (primary), + MLP (comparison).
- **CatBoost hyperparameters of the models used in the web application** (replication 1, `fit_catboost_1`; `iterations = 100` in all models):

  | Model | `max_depth` | `learning_rate` | `min_child_samples` | `subsample` | `colsample_bylevel` | `scale_pos_weight` |
  |---|---|---|---|---|---|---|
  | High-risk | 6 | 0.10 | 10 | 1.0 | 0.8 | 2 |
  | Non-high-risk | 4 | 0.05 | 20 | 0.5 | 0.6 | 2 |
  | Whole cohort | 4 | 0.09 | 10 | 0.7 | 0.7 | 2 |

- **CatBoost search space:** `max_depth` 1–7 · `learning_rate` 0.01–0.10 · `min_child_samples` 10–40 · `subsample` 0.5–1.0 · `colsample_bylevel` 0.4–1.0 · `scale_pos_weight` 2–6; fixed `iterations = 100`. Full per-model spaces are in [`search_spaces.py`](search_spaces.py).
- **Random seed:** a fixed seed of 42 is used where a random state is required — data splitting, cross-validation, and every estimator (`random_state` / `random_seed` / `seed = 42`).
- **Cross-validation seed:** `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`.
- **Compute:** CPU (`task_type = CPU`).

## Key library versions

Python 3.8.5 · catboost 1.2.7 · xgboost 2.1.1 · scikit-learn 1.3.2 · shap 0.44.1 · hyperopt 0.2.7 · imbalanced-learn 0.12.4 · numpy 1.24.4 · pandas 2.0.3 · scipy 1.10.1. Full pinned versions are in [`requirements.txt`](requirements.txt).

## Data availability

The individual-level clinical data cannot be shared publicly or transferred outside the institution: the study was approved for internal institutional use only, and under the institutional data-governance policy only analytical results may be exported from the secure data environment.

Independent researchers may request secure access by submitting a research protocol to the Information Convergence Team, Catholic Information Convergence Institute, Catholic Medical Center (lily7shin@cmcnu.or.kr), followed by Institutional Review Board approval and the related institutional procedures. After approval, the data can be analysed only within the institution's secure data environment, and only aggregate results may be exported.

The shareable aggregate materials are provided in this repository: the definitions of the variables used in the analysis ([Variables](#variables)), the hyperparameters of the final CatBoost models ([Model & hyperparameter summary](#model--hyperparameter-summary)), and the complete analysis code with a Dockerized environment.


## Citation

If you use this code, please cite the associated manuscript (citation to be updated upon publication):

> Bak SE, Lee C, Choi S, Jung S, Park H, Lee Y-J, Choi B, Choi YJ. *Artificial intelligence-based prediction of ovarian cancer using clinico-genetic data: a multicentre development and external comparison study.* (Under review.)
