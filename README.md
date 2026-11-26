# Decision-Relevant Risk Calibration in Supply Chain Operations

**Empirical Systems Engineering and Modeling (ESE 2026), BME VIK – Homework**
Majd Kassem · PhD student

## Research question

How does probability calibration near operational risk thresholds affect qualitative risk classification
(LOW / MEDIUM / HIGH) and the resulting decision-support workflow?

The project extends the ICIES 2026 paper *An Explainable AI Decision Layer for Human-in-the-loop SAP ERP Workflow
Integration in Supply Chain Operations*. That paper reports global calibration (Brier score, ECE). This homework asks
whether the model is calibrated **where decisions are made**, at the landmarks 0.50 and 0.75 that map
probabilities onto the qualitative risk classes driving the SAP-oriented decision layer.

## Course methods used

| Phase | Method | Notebook section |
|---|---|---|
| Data analysis | Profiling, EDA, Cramér's V association profile | §1 |
| Engineering modelling | Causal DAG, d-separation implications, stratified χ² CI tests, DAG falsification and revision | §2 |
| Data analysis | Global and local calibration, conditioning on the causal driver | §3–§4 |
| Model construction | Qualitative abstraction: landmarks, regions, region profiles, transitions, landmark sources | §5 |
| Validation | Order-disjoint calibration/evaluation split, paired cluster bootstrap | §6 |
| Reasoning | Answer Set Programming: consistency check and landmark optimisation | §7 |
| Reasoning | Formal Concept Analysis of operating modes | §8 |
| Verification | Hypothesis log, parametric calibration test, lineup (visual inference) | §6.1, §9 |
| Data quality | Completeness, balance, label accuracy, coverage, record independence (ISO/IEC 5259-2 aspects) | §1.4 |

## Validation repair — rerun required

The main notebook now retrains the decision model using **order-disjoint** data:
approximately 60% of orders for training, 20% for calibration/method selection, and 20% for final evaluation.
The original paper scripts and frozen predictions are retained as historical inputs, not used by this rerun.
Preprocessing is fitted only on training items. Calibration methods are selected by grouped CV within calibration data.
Density-based landmarks are also selected on calibration data, never on evaluation data.

The calibration null test and visual lineup now use one outcome per order and the mean prediction within
that order. This is an **order-weighted** diagnostic, distinct from item-weighted descriptive ECE and routing
metrics. It assumes independent orders; dependencies across customers or time remain possible.

A non-rejected null does not prove calibration. DAG revision and conditional-independence checks are
exploratory and cannot establish causation. Workflow comparisons simulate routing with fixed historical outcomes;
they do not demonstrate that expediting reduces delays or that staff workload has improved.

**Status:** code changes have focused synthetic validation, but the full dataset rerun is pending.
The notebook outputs have been cleared deliberately. Existing `results/ese_calibration/` files are **legacy
results from the old experiment** and must not be cited as results of the revised design.
Revised runs write only to `results/ese_calibration_grouped/`. Do not submit the old numerical conclusions
as evidence for this version. Inspect new outputs before writing final findings.

Run the checks with `python -m unittest discover -s tests`.

## Use of generative AI

This course lists the use of GenAI among its objectives, for technical tasks such as code generation,
information structuring, model generation and diagram creation. In that spirit, and for transparency:

- **Author's own work:** the research question and the homework proposal, the dataset choice, the predictive model,
  and the SAP-oriented decision layer and human-in-the-loop policy (from the author's ICIES 2026 paper).
- **AI-assisted (Claude, Anthropic):** writing and structuring the analysis notebook code, including the causal DAG
  tests, calibration methods, bootstrap, ASP and FCA cells. Also drafting the explanatory text, the figures and this
  README.
- **Verification:** every number in the notebook and in this README is computed by the code in this repository. The
  revised notebook requires an end-to-end rerun from raw data before its outputs can be verified (fixed random seeds). The author is
  responsible for the content and its interpretation.

## Repository layout

```
ese_calibration_homework.ipynb   main deliverable (executed, with outputs)
ese_calibration_homework.py      same notebook in percent format (py:percent)
requirements.txt
data/                            ⚠️ YOU must put DataCoSupplyChainDataset.csv here (not versioned, see below)
results/decision_layer_results.csv   frozen holdout predictions of the paper's decision model (input)
results/ese_calibration/         legacy outputs (old design; do not use for revised conclusions)
results/ese_calibration_grouped/ revised outputs generated only after rerunning
scripts_and_models/12_decision_layer.py      regenerates decision_layer_results.csv (needs lightgbm)
scripts_and_models/18_calibration_analysis.py the paper's original calibration analysis (for comparison)
```

## ⚠️ Required: download the dataset first

The dataset is **not included in this repository** (it is ~96 MB). The notebook **will not run** until you
download it and place it at exactly this path:

```
empirical_data_modeling/data/DataCoSupplyChainDataset.csv
```

1. Download **`DataCoSupplyChainDataset.csv`** from one of these sources (same file):
   - Kaggle: <https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis>
     (requires a free Kaggle account)
   - Mendeley Data (no account needed, CC BY 4.0): <https://data.mendeley.com/datasets/8gx2fvg2k6/5>
2. Put the file in the `data/` folder of this repository. Keep the file name **exactly**
   `DataCoSupplyChainDataset.csv`, because the notebook and scripts read it from `data/DataCoSupplyChainDataset.csv`.
3. Check that it is in the right place:
   ```bash
   ls -lh data/DataCoSupplyChainDataset.csv    # ~96 MB, 180,519 rows
   ```

If the file is missing or in another folder, the first data cell fails with `FileNotFoundError`.

## How to run

1. Make sure the dataset is in `data/` (see the section above).
2. Create an environment and install the requirements:
   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the notebook **from the repository root** (it uses relative paths):
   ```bash
   jupyter notebook ese_calibration_homework.ipynb    # Run → Run All Cells
   ```
   or run it as a script: `python ese_calibration_homework.py`. The revised version includes LightGBM retraining; runtime depends on the machine.

Optional: `pip install clingo` solves the ASP program with clingo; without it, an equivalent exhaustive search
is used. `pip install ydata-profiling` also writes an HTML profiling report. For historical reproduction only, to regenerate the frozen predictions,
run `python scripts_and_models/12_decision_layer.py` (requires `lightgbm`).

DAGitty models (`results/ese_calibration/dag_v1.dagitty`, `dag_v2.dagitty`) can be pasted into
[dagitty.net](https://dagitty.net) to reproduce the causal diagrams.

