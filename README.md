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

## Key findings

1. **Causal model.** The domain-prior DAG is falsified: order status is associated with lateness and is fully
   determined by payment type, because cancelled and fraud-suspected orders are always labelled "not late". The
   revised DAG has no violated implication. Given the model's features, lateness depends on the shipping mode only.
2. **Hidden miscalibration.** The class-weighted model behind the decision layer has holdout ECE ≈ 0.037. That is
   about 5× the 0.007 reported for the un-weighted model. It under-predicts risk for every shipping mode, and a
   parametric calibration test rejects calibration (p ≈ 0.001), as does a lineup.
3. **Mechanism.** The miscalibration is caused by `class_weight="balanced"`. A parameter-free, analytic prior-shift
   correction (odds × π/(1−π), π = 0.548) reproduces the observed late rate of every mode to within 0.003. It uses
   no outcome data, and order-grouped CV selects it over Platt, Beta and isotonic calibration.
4. **The error sits on a landmark.** Second Class orders are predicted ≈ 0.73 but are late ≈ 77 % of the time, so
   the original MEDIUM class breaks its own qualitative promise.
5. **Recalibration** lowers evaluation ECE from 0.038 to 0.006 (calibration no longer rejected, p ≈ 0.25) and makes
   every class consistent. About 14 % of items change class, all Second Class orders moving MEDIUM → HIGH.
6. **Workflow impact.** Review load is almost unchanged (34.9 % → 35.5 %), but escalation load nearly doubles
   (17.5 % → 30.9 %). Late capture by expedite actions rises from 29.6 % to 48.5 %, HIGH precision falls from 0.93 to
   0.86, and expected human overrides rise from 4.0 % to 5.0 % of items. All differences are significant under a
   paired order-level bootstrap.
7. **Reasoning.** ASP selects τ_HIGH = 0.755 as the cheapest robust landmark that keeps every class consistent.
   FCA confirms in rule form that "raw MEDIUM ⇒ calibrated HIGH".

All claims are collected with their tests in `results/ese_calibration/hypothesis_log.csv`.

Side finding for the paper: the original 80/20 split is item-level, and 85 % of holdout items belong to orders that
also have items in the training split.

## Use of generative AI

This course lists the use of GenAI among its objectives, for technical tasks such as code generation,
information structuring, model generation and diagram creation. In that spirit, and for transparency:

- **Author's own work:** the research question and the homework proposal, the dataset choice, the predictive model,
  and the SAP-oriented decision layer and human-in-the-loop policy (from the author's ICIES 2026 paper).
- **AI-assisted (Claude, Anthropic):** writing and structuring the analysis notebook code, including the causal DAG
  tests, calibration methods, bootstrap, ASP and FCA cells. Also drafting the explanatory text, the figures and this
  README.
- **Verification:** every number in the notebook and in this README is computed by the code in this repository. The
  notebook runs end-to-end from the raw data and reproduces all outputs (fixed random seeds). The author is
  responsible for the content and its interpretation.

## Repository layout

```
ese_calibration_homework.ipynb   main deliverable (executed, with outputs)
ese_calibration_homework.py      same notebook in percent format (py:percent)
requirements.txt
data/                            ⚠️ YOU must put DataCoSupplyChainDataset.csv here (not versioned, see below)
results/decision_layer_results.csv   frozen holdout predictions of the paper's decision model (input)
results/ese_calibration/         figures, tables, DAGitty models, ASP program produced by the notebook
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
   or run it as a script: `python ese_calibration_homework.py`. Runtime is about 20 seconds.

Optional: `pip install clingo` solves the ASP program with clingo; without it, an equivalent exhaustive search
is used. `pip install ydata-profiling` also writes an HTML profiling report. To regenerate the frozen predictions,
run `python scripts_and_models/12_decision_layer.py` (requires `lightgbm`).

DAGitty models (`results/ese_calibration/dag_v1.dagitty`, `dag_v2.dagitty`) can be pasted into
[dagitty.net](https://dagitty.net) to reproduce the causal diagrams.
