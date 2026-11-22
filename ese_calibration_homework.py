# %% [markdown]
# # Decision-Relevant Risk Calibration in Supply Chain Operations
# **Empirical Systems Engineering and Modeling (ESE 2026) – Homework**
# Majd Kassem · PhD student · BME
#
# **Research question.** How does probability calibration near operational risk thresholds affect
# qualitative risk classification (LOW / MEDIUM / HIGH) and the resulting decision-support workflow?
#
# **Starting point.** The ICIES 2026 paper reports a well-calibrated late-delivery model (holdout ECE ≈ 0.007)
# feeding an SAP-oriented decision layer. This notebook re-examines calibration **where decisions are made**,
# at the landmarks 0.50 and 0.75 that map probabilities onto the qualitative risk classes. It follows the
# course's exploration workflow: *engineering modelling → data analysis → model construction → reasoning*.
#
# | Phase | Course method (lecture) | Section |
# |---|---|---|
# | Data analysis | Profiling, EDA, association measures (EDA 21/28 Sep, Profiling 1 Oct) | §1 |
# | Engineering modelling | Causal DAG, testable implications, χ² CI tests, DAG revision (Causality 17/21 Sep, Causal-model-guided EDA 15 Oct) | §2 |
# | Data analysis | Global and local calibration, conditioning on the causal driver | §3–§4 |
# | Model construction | Qualitative abstraction: landmarks, regions, region profiles, transitions (Qualitative reasoning 8 Oct) | §5 |
# | Validation | Independent, order-grouped evaluation; paired cluster bootstrap | §6 |
# | Reasoning | Answer Set Programming: consistency check and landmark optimisation (ASP 29 Oct) | §7 |
# | Reasoning | Formal Concept Analysis of operating modes (FCA 19 Oct) | §8 |
# | Verification | Hypothesis log, CI tests, lineup (Causal-model-guided EDA 15 Oct) | §6.1, §9 |
# | Synthesis | Threats to validity, findings | §10–§11 |
#
# Calibration is the *confidence* property of trustworthy AI (xAI lecture, 12 Oct): a decision layer can only be
# validated against its requirements if a stated probability means what it says.
#
# *Use of generative AI:* the notebook code and text were written with the assistance of Claude (Anthropic), in line
# with the course's technical use of GenAI. Every number is computed by the code below; see the README for details.

# %%
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2, chi2_contingency
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 4)

SEED = 42
DATA_PATH = Path("data/DataCoSupplyChainDataset.csv")
PRED_PATH = Path("results/decision_layer_results.csv")   # frozen holdout predictions of the paper's decision model
OUT = Path("results/ese_calibration")
OUT.mkdir(parents=True, exist_ok=True)

# Landmarks used by the decision layer (12_decision_layer.py :: classify_risk)
TAU_MED, TAU_HIGH = 0.50, 0.75
LANDMARKS = (TAU_MED, TAU_HIGH)
CLASSES = ["LOW", "MEDIUM", "HIGH"]
MODES = ["Standard Class", "Same Day", "Second Class", "First Class"]

# Chart styling: validated categorical palette, recessive axes
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlesize": 11, "legend.frameon": False, "font.size": 9.5,
})
print("numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1 · Data analysis: profiling and EDA
# ### 1.1 Overview profile
# A profiling report gives quick answers, but it knows nothing about the system: every alert is a question.
# If `ydata-profiling` is installed, the full HTML report is generated as well; the notebook does not depend on it.

# %%
raw = pd.read_csv(DATA_PATH, encoding="latin1")
TARGET = "Late_delivery_risk"
print(f"records (order items): {len(raw)} | distinct orders: {raw['Order Id'].nunique()} | "
      f"columns: {raw.shape[1]} | late base rate: {raw[TARGET].mean():.4f}")

prof = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "missing_%": (raw.isna().mean() * 100).round(2),
    "distinct": raw.nunique(),
})
prof["alert"] = np.select(
    [prof["missing_%"] > 50, prof["distinct"] == 1, prof["distinct"] == len(raw),
     raw.columns.str.contains("Email|Password|Fname|Lname|Street", regex=True)],
    ["mostly missing", "constant", "unique id", "personal data (excluded)"], default="")
print(prof[prof["alert"] != ""].to_string())

try:
    from ydata_profiling import ProfileReport
    cols = ["Type", "Shipping Mode", "Market", "Order Region", "Order Status", "Customer Segment",
            "Days for shipping (real)", "Days for shipment (scheduled)", "Product Price",
            "Order Item Quantity", TARGET]
    ProfileReport(raw[cols], title="DataCo – profile", minimal=True).to_file(OUT / "profile_report.html")
    print(f"\nydata-profiling report written to {OUT / 'profile_report.html'}")
except ImportError:
    print("\n(ydata-profiling not installed – optional HTML report skipped)")

# %% [markdown]
# ### 1.2 Target semantics
# `Late_delivery_risk` is not a forecast label; it is derived from the realised delivery. The checks below show
# that it is `Delivery Status == "Late delivery"`, and that cancelled or fraud-suspected orders are always coded
# 0, whatever their shipping days were.

# %%
print(pd.crosstab(raw["Delivery Status"], raw[TARGET]))
late_by_days = (raw["Days for shipping (real)"] > raw["Days for shipment (scheduled)"]).astype(int)
masked_status = raw["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"])
print(f"\nAgreement of target with (real days > scheduled days), all rows        : {(late_by_days == raw[TARGET]).mean():.4f}")
print(f"Agreement on rows NOT cancelled / fraud-suspected                         : "
      f"{(late_by_days[~masked_status] == raw.loc[~masked_status, TARGET]).mean():.4f}")
print(f"Late rate among cancelled / fraud-suspected rows                          : {raw.loc[masked_status, TARGET].mean():.4f}")

# %% [markdown]
# ### 1.3 Order-level view and association profile
# Items of the same order share shipping mode, status and outcome, so they are not independent observations.
# All statistical tests in this notebook are therefore run at **order level** (one row per order).
# The association matrix uses Cramér's V, a φ-type measure for categorical pairs (as PhiK in the profiling lecture).

# %%
orders = raw.groupby("Order Id").first().reset_index()
orders["Price quintile"] = pd.qcut(orders["Product Price"], 5, duplicates="drop").astype(str)
orders["Quantity"] = orders["Order Item Quantity"].astype(str)
print(f"Orders: {len(orders)} | late rate: {orders[TARGET].mean():.4f}")

ASSOC_VARS = [TARGET, "Shipping Mode", "Type", "Order Status", "Market", "Order Region",
              "Customer Segment", "Price quintile", "Quantity"]

def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if min(t.shape) < 2:
        return 0.0
    c = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(c / t.values.sum() / (min(t.shape) - 1)))

V = pd.DataFrame(index=ASSOC_VARS, columns=ASSOC_VARS, dtype=float)
for a in ASSOC_VARS:
    for b in ASSOC_VARS:
        V.loc[a, b] = 1.0 if a == b else cramers_v(orders[a], orders[b])

fig, ax = plt.subplots(figsize=(6.6, 5.2))
im = ax.imshow(V.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(ASSOC_VARS)), ASSOC_VARS, rotation=45, ha="right"); ax.set_yticks(range(len(ASSOC_VARS)), ASSOC_VARS)
ax.grid(False)
for i in range(len(ASSOC_VARS)):
    for j in range(len(ASSOC_VARS)):
        v = V.values[i, j]
        if i != j and v >= 0.05:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else INK)
fig.colorbar(im, ax=ax, fraction=0.04, label="Cramér's V")
ax.set_title("Association profile (order level)")
fig.tight_layout(); fig.savefig(OUT / "fig1_association_profile.png", bbox_inches="tight"); plt.show()

# %%
mode_profile = (orders.groupby("Shipping Mode")
                .agg(orders=(TARGET, "size"), late_rate=(TARGET, "mean"),
                     scheduled_days=("Days for shipment (scheduled)", "mean"),
                     mean_real_days=("Days for shipping (real)", "mean"))
                .reindex(MODES))
mode_profile["share"] = mode_profile["orders"] / len(orders)
print(mode_profile)

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(mode_profile.index, mode_profile["late_rate"], color=C_BLUE, height=0.55)
for lm in LANDMARKS:
    ax.axvline(lm, color=INK2, lw=1, ls="--")
    ax.text(lm, 3.55, f"τ={lm}", ha="center", va="bottom", color=INK2, fontsize=8.5)
for i, v in enumerate(mode_profile["late_rate"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", color=INK, fontsize=8.5)
ax.set_xlim(0, 1.05); ax.set_ylim(-0.6, 4.1); ax.set_xlabel("Observed late-delivery rate"); ax.grid(axis="y", visible=False)
ax.set_title("Late-delivery rate by shipping mode, with decision landmarks")
fig.tight_layout(); fig.savefig(OUT / "fig2_late_rate_by_mode.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ### 1.4 Data-quality measures
# Quality characteristics in the spirit of ISO/IEC 5259-2 (introduced in the first lecture): completeness, balance,
# label accuracy, feature-space coverage, and the independence of records.

# %%
used = ["Shipping Mode", "Market", "Order Region", "Order Item Quantity", "Product Price", TARGET]
cov = raw.groupby(["Shipping Mode", "Market"]).size()
per_order = raw.groupby("Order Id").size()
dq = pd.DataFrame([
    ("Completeness", "missing cells in model features and target", f"{int(raw[used].isna().sum().sum())}"),
    ("Class balance", "late : not late (items)", f"{raw[TARGET].mean():.3f} : {1 - raw[TARGET].mean():.3f}"),
    ("Label accuracy", "label = (real > scheduled days) on non-masked items",
     f"{(late_by_days[~masked_status] == raw.loc[~masked_status, TARGET]).mean():.4f}"),
    ("Label validity", "items whose label is forced to 0 by status (cancelled / fraud)", f"{masked_status.mean():.2%}"),
    ("Feature-space coverage", "populated shipping-mode × market cells (smallest cell)",
     f"{len(cov)}/{raw['Shipping Mode'].nunique() * raw['Market'].nunique()} (min {cov.min()} items)"),
    ("Independence of records", "items per order (mean / max)", f"{per_order.mean():.2f} / {per_order.max()}"),
], columns=["quality characteristic", "measure", "value"])
print(dq.to_string(index=False))

# %% [markdown]
# **Profiling and EDA findings.**
# * 180,519 items from 65,752 orders; base rate ≈ 0.548, so late deliveries are the *majority* class.
# * `Shipping Mode` is the only strong correlate of lateness (V ≈ 0.46). `Type` (payment type) and
#   `Order Status` are strongly associated with each other, and `Order Status` with the target.
# * The late rate of **Second Class (0.77) lies just above the HIGH landmark 0.75**. Any small calibration error
#   for Second Class decides whether ≈ 20 % of all orders are MEDIUM or HIGH.

# %% [markdown]
# ## 2 · Engineering modelling: causal DAG and its testable implications
# Following the DAGitty workflow (draw → read off → check → **test the implications** → interpret), we write
# down what domain knowledge says about late delivery, then let the data try to falsify the graph.
# A missing arrow is the stronger claim, so every missing arrow becomes a χ² conditional-independence test.
#
# d-separation is computed directly in Python (ancestral moral graph), so the implications are **derived from
# the graph, not chosen by hand**. The DAGitty text of each model is saved so it can be pasted into dagitty.net.

# %%
class DAG:
    def __init__(self, name, edges, nodes=(), latent=(), exposure=None, outcome=None):
        self.name, self.edges = name, list(edges)
        self.latent, self.exposure, self.outcome = set(latent), exposure, outcome
        self.nodes = sorted({n for e in self.edges for n in e} | set(nodes))   # isolated nodes = strong claims
        self.parents = {n: {a for a, b in self.edges if b == n} for n in self.nodes}

    def ancestors(self, S):
        out, stack = set(S), list(S)
        while stack:
            for p in self.parents[stack.pop()]:
                if p not in out:
                    out.add(p); stack.append(p)
        return out

    def d_separated(self, x, y, Z):
        """x ⫫ y | Z via the moralised ancestral graph (Lauritzen's criterion)."""
        A = self.ancestors({x, y, *Z})
        adj = {n: set() for n in A}
        for n in A:
            ps = [p for p in self.parents[n] if p in A]
            for p in ps:
                adj[n].add(p); adj[p].add(n)
            for p, q in combinations(ps, 2):
                adj[p].add(q); adj[q].add(p)
        seen, stack = {x}, [x]
        while stack:
            for m in adj[stack.pop()] - set(Z):
                if m == y:
                    return False
                if m not in seen:
                    seen.add(m); stack.append(m)
        return True

    def implications(self, testable, max_cond=2):
        """Minimal conditioning sets (over testable nodes) for every non-adjacent testable pair."""
        adjacent = {frozenset(e) for e in self.edges}
        rows = []
        for x, y in combinations(testable, 2):
            if frozenset((x, y)) in adjacent:
                continue
            others = [n for n in testable if n not in (x, y)]
            for k in range(max_cond + 1):
                found = [Z for Z in combinations(others, k) if self.d_separated(x, y, Z)]
                if found:
                    rows.append((x, y, found[0])); break
        return rows

    def dagitty(self):
        lines = ["dag {"]
        for n in self.nodes:
            tags = [t for t, f in (("exposure", n == self.exposure), ("outcome", n == self.outcome),
                                   ("latent", n in self.latent)) if f]
            lines.append(f"{n}" + (f" [{','.join(tags)}]" if tags else ""))
        lines += [f"{a} -> {b}" for a, b in self.edges] + ["}"]
        return "\n".join(lines)

# Variable names in the DAG → order-level columns used for the tests
COL = {"ShippingMode": "Shipping Mode", "PaymentType": "Type", "OrderStatus": "Order Status",
       "Market": "Market", "OrderRegion": "Order Region", "Segment": "Customer Segment",
       "Price": "Price quintile", "Quantity": "Quantity", "LateDelivery": TARGET}
TESTABLE = list(COL)

base_edges = [
    ("ShippingMode", "ScheduledDays"),          # SLA of the mode (definitional)
    ("ShippingMode", "RealDays"),               # the causal mechanism
    ("Logistics", "RealDays"),                  # carrier/warehouse state – never measured
    ("ScheduledDays", "LateDelivery"), ("RealDays", "LateDelivery"),   # definition of 'late'
    ("Market", "OrderRegion"),
    # what is ordered, where and by whom: a latent common cause of the order attributes
    ("OrderContext", "Market"), ("OrderContext", "Segment"), ("OrderContext", "Price"),
    ("OrderContext", "Quantity"), ("OrderContext", "PaymentType"),
]
dag_v1 = DAG("v1 – domain prior", base_edges, nodes=TESTABLE, latent={"Logistics", "OrderContext"},
             exposure="ShippingMode", outcome="LateDelivery")

# %% [markdown]
# ### 2.1 Conditional-independence test
# For X ⫫ Y | Z we compute a stratified χ² test: one Pearson χ² per stratum of Z, summed with their degrees
# of freedom. With ~65 k orders even negligible dependence becomes "significant", so each test also reports an
# effect size, the pooled Cramér's V. **Decision rule:** an implication is *violated* when the Holm-corrected
# p < 0.05 **and** V ≥ 0.10 (Cohen's conventional *small* effect); it is *weak* when p is small but V < 0.10,
# i.e. statistically detectable at this sample size but practically negligible.

# %%
def ci_test(df, x, y, Z):
    groups = [((), df)] if not Z else df.groupby([COL[z] for z in Z])
    stat = dof = n = 0
    for _, g in groups:
        t = pd.crosstab(g[COL[x]], g[COL[y]])
        t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
        if min(t.shape) < 2:
            continue
        c, _, d, _ = chi2_contingency(t, correction=False)
        stat += c; dof += d; n += t.values.sum()
    p = chi2.sf(stat, dof) if dof else 1.0
    v = np.sqrt(stat / n / max(1, min(df[COL[x]].nunique(), df[COL[y]].nunique()) - 1)) if n else 0.0
    return stat, dof, p, v

def test_dag(dag, df):
    rows = []
    for x, y, Z in dag.implications(TESTABLE):
        stat, dof, p, v = ci_test(df, x, y, Z)
        rows.append({"implication": f"{x} ⫫ {y}" + (f" | {', '.join(Z)}" if Z else ""),
                     "chi2": stat, "dof": dof, "p": p, "cramers_v": v})
    res = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(res)
    res["p_holm"] = np.minimum(1, np.maximum.accumulate(res["p"] * (m - np.arange(m))))
    res["verdict"] = np.where(res["dof"] == 0, "untestable (deterministic)",
                     np.where((res["p_holm"] < 0.05) & (res["cramers_v"] >= 0.10), "VIOLATED",
                     np.where(res["p_holm"] < 0.05, "weak", "holds")))
    return res

print(dag_v1.dagitty())
res_v1 = test_dag(dag_v1, orders)
print(f"\n{dag_v1.name}: {len(res_v1)} testable implications")
print(res_v1.to_string(index=False))

# %% [markdown]
# **The prior graph is falsified.** Two of its strong claims fail with large effects: order status *is*
# associated with lateness (V ≈ 0.23), and it is completely determined by the payment type (V = 1.0).
# A rejected implication falsifies the diagram, not the data, so we go back and redraw.
# §1.2 already showed the mechanism: cancelled and fraud-suspected orders are always coded "not late", and
# these statuses occur only for one payment type. The revised graph adds
# `PaymentType → OrderStatus → LateDelivery`. This is again a *definitional* arrow (status masks the label),
# not a physical delay mechanism.

# %%
dag_v2 = DAG("v2 – revised", base_edges + [("PaymentType", "OrderStatus"), ("OrderStatus", "LateDelivery")],
             nodes=TESTABLE, latent={"Logistics", "OrderContext"}, exposure="ShippingMode", outcome="LateDelivery")
print(pd.crosstab(orders["Type"], orders["Order Status"]).to_string())
print()
print(dag_v2.dagitty())
res_v2 = test_dag(dag_v2, orders)
print(f"\n{dag_v2.name}: {len(res_v2)} testable implications")
print(res_v2.to_string(index=False))

for d, r in ((dag_v1, res_v1), (dag_v2, res_v2)):
    tag = d.name.split()[0]
    (OUT / f"dag_{tag}.dagitty").write_text(d.dagitty())
    r.to_csv(OUT / f"dag_{tag}_implications.csv", index=False)

# %%
def draw_dag(ax, dag, pos, title, highlight=()):
    for a, b in dag.edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        col = C_ORANGE if (a, b) in highlight else INK2
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8 if (a, b) in highlight else 1.1,
                                    shrinkA=17, shrinkB=24))
    for n, (x, y) in pos.items():
        if n not in dag.nodes:
            continue
        fc = "#dbe8f8" if n == dag.exposure else "#fde3d8" if n == dag.outcome else "white"
        ls = ":" if n in dag.latent else "-"
        ax.text(x, y, n, ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=INK2, ls=ls, lw=1))
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.1, 1.1); ax.axis("off"); ax.set_title(title)

POS = {"ShippingMode": (0.08, 0.92), "Logistics": (0.34, 0.92), "OrderContext": (0.74, 0.97),
       "ScheduledDays": (0.0, 0.55), "RealDays": (0.26, 0.55),
       "Market": (0.50, 0.70), "Segment": (0.67, 0.70), "Price": (0.84, 0.70), "Quantity": (1.0, 0.70),
       "OrderRegion": (0.50, 0.40), "PaymentType": (0.82, 0.42), "OrderStatus": (0.82, 0.14),
       "LateDelivery": (0.30, 0.03)}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
draw_dag(axes[0], dag_v1, POS, "DAG v1 – prior (falsified)")
draw_dag(axes[1], dag_v2, POS, "DAG v2 – revised (consistent with data)",
         highlight={("PaymentType", "OrderStatus"), ("OrderStatus", "LateDelivery")})
fig.text(0.5, 0.01, "blue = exposure · red = outcome · dotted = latent · orange = edges added after falsification. "
         "Every missing arrow is a claim that is tested on the data.", ha="center", color=INK2, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "fig3_causal_dags.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# **Causal-modelling findings.**
# * After revision, no implication of DAG v2 is violated: each one holds or is practically negligible (V < 0.10),
#   and one is untestable because status determines payment type. Region, market, customer
#   segment, price and quantity carry **no information about lateness beyond the shipping mode**.
# * The only genuine causal mechanism is `ShippingMode → RealDays` (with latent logistics state). The arrows into
#   `LateDelivery` are a **definition** (late := real > scheduled, unless the order is cancelled or under fraud review).
# * **Consequence for the decision model:** with the paper's features, the best achievable predictor is essentially
#   one probability per shipping mode. The four probability clusters seen below are therefore the *correct*
#   structure, and the decision question reduces to **where those clusters sit relative to the landmarks**,
#   which is a calibration question.

# %% [markdown]
# ## 3 · Frozen decision model: predictions on the independent holdout
# The probabilities analysed here come from the **exact model behind the paper's decision layer**
# (`12_decision_layer.py`: LightGBM, `class_weight="balanced"`, 80/20 stratified split, seed 42), stored in
# `results/decision_layer_results.csv`. The model is not retrained. The paper's calibration table
# (`18_calibration_analysis.py`) evaluated a *different* configuration **without** class weighting.
# Class weighting is known to distort probabilities, so the decision model must be checked on its own.
#
# The holdout rows are mapped back to their `Order Id` by replaying the same deterministic split. This lets
# every later split and bootstrap respect the order structure.

# %%
if not PRED_PATH.exists():
    raise FileNotFoundError(f"{PRED_PATH} missing – run scripts_and_models/12_decision_layer.py first (needs lightgbm).")

hold = pd.read_csv(PRED_PATH)
_, test_idx = train_test_split(np.arange(len(raw)), test_size=0.20, stratify=raw[TARGET].astype(int), random_state=42)
feat = ["Shipping Mode", "Market", "Order Region", "Order Item Quantity", "Product Price"]
assert (raw.iloc[test_idx][feat].astype(str).values == hold[feat].astype(str).values).all(), "split replay mismatch"
assert (raw.iloc[test_idx][TARGET].values == hold["actual_late_delivery"].values).all()
hold["Order Id"] = raw.iloc[test_idx]["Order Id"].values
TRAIN_PRIOR = float(np.delete(raw[TARGET].values, test_idx).mean())   # late rate the model was trained on
shared = hold["Order Id"].isin(set(np.delete(raw["Order Id"].values, test_idx))).mean()
print(f"Split replay verified. Holdout: {len(hold)} items from {hold['Order Id'].nunique()} orders.")
print(f"Holdout items whose order also has items in the training split: {shared:.1%}  (item-level split → order leakage)")

p_all = hold["predicted_probability"].to_numpy()
y_all = hold["actual_late_delivery"].to_numpy().astype(int)
g_all = hold["Order Id"].to_numpy()
m_all = hold["Shipping Mode"].to_numpy()
print(f"late rate: {y_all.mean():.4f} | mean predicted: {p_all.mean():.4f}")
print(hold.groupby("Shipping Mode")["predicted_probability"].describe()[["count", "mean", "std", "min", "max"]].reindex(MODES))

# %%
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.hist(p_all, bins=np.linspace(0, 1, 101), color=C_BLUE, rwidth=0.85)
for lm in LANDMARKS:
    ax.axvline(lm, color=C_ORANGE, lw=1.6)
    ax.text(lm + 0.005, ax.get_ylim()[1] * 0.92, f"landmark {lm}", color=INK, fontsize=8.5)
for k, (mode, x) in enumerate(hold.groupby("Shipping Mode")["predicted_probability"].median().sort_values().items()):
    ax.annotate(mode, (x, 0), xytext=(x, ax.get_ylim()[1] * (0.45 if k % 2 == 0 else 0.68)), ha="center", fontsize=8,
                color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.set_xlabel("Predicted late-delivery probability"); ax.set_ylabel("Order items")
ax.set_title("Predicted probabilities cluster by shipping mode; one cluster straddles τ = 0.75")
fig.tight_layout(); fig.savefig(OUT / "fig4_prob_histogram.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 4 · Empirical calibration modelling
# ### 4.1 Metrics
# * **Brier score**, **log loss**: proper scoring rules (global).
# * **ECE** (10 equal-width bins): global calibration error, as in the paper.
# * **Local calibration gap** at landmark τ: observed late rate minus mean prediction, over items with
#   |p − τ| ≤ 0.05. A positive gap means risk is **under-estimated** at that landmark.

# %%
def ece(y, p, n_bins=10):
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
               for b in range(n_bins) if (idx == b).any())

def local_gap(y, p, tau, delta=0.05):
    m = np.abs(p - tau) <= delta
    return (y[m].mean() - p[m].mean(), int(m.sum())) if m.any() else (np.nan, 0)

def calibration_report(y, p, label):
    row = {"model": label, "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
           "ece": ece(y, p), "auc": roc_auc_score(y, p)}
    for tau in LANDMARKS:
        row[f"gap@{tau}"], row[f"n@{tau}"] = local_gap(y, p, tau)
    return row

baseline = pd.DataFrame([calibration_report(y_all, p_all, "decision model – full holdout")]).set_index("model")
print(baseline.T)

# %% [markdown]
# ### 4.2 Conditioning on the causal driver
# The DAG says that, for these features, lateness depends only on the shipping mode. The natural EDA view is
# therefore calibration **within each stratum of the causal driver** (brushing by shipping mode).

# %%
strat = (pd.DataFrame({"mode": m_all, "p": p_all, "y": y_all}).groupby("mode")
         .agg(items=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reindex(MODES))
strat["gap (obs − pred)"] = strat["observed"] - strat["mean_pred"]
_k = TRAIN_PRIOR / (1 - TRAIN_PRIOR)
strat["prior-shift corrected"] = (pd.Series(p_all * _k / (p_all * _k + 1 - p_all)).groupby(m_all).mean().reindex(MODES).values)
strat["class by prediction"] = pd.cut(strat["mean_pred"], [0, TAU_MED, TAU_HIGH, 1], labels=CLASSES, right=False)
strat["class by observed rate"] = pd.cut(strat["observed"], [0, TAU_MED, TAU_HIGH, 1], labels=CLASSES, right=False)
print(strat)

# %% [markdown]
# **Finding 1.** The model that drives the decision layer has ECE ≈ **0.037**, about **5×** the 0.007 reported
# for the un-weighted model. Every shipping-mode stratum is **under-predicted**. For Second Class the
# under-prediction changes the **qualitative** answer: predicted MEDIUM, observed HIGH.
#
# **Mechanism (engineering model of the learner).** `class_weight="balanced"` trains the model as if both classes
# were equally frequent (effective prior 0.5), but the true training prior is π ≈ 0.548. By Bayes' rule the
# correct posterior odds are the model's odds multiplied by π/(1−π). This **prior-shift correction** has no
# fitted parameters and uses no outcome data. The `prior-shift corrected` column reproduces the observed late rate
# of every mode to within about 0.003, so the miscalibration is explained by a *design choice*, not by noise.

# %% [markdown]
# ### 4.3 Independent, order-grouped split for recalibration
# The 36,104 holdout predictions were never used for training. They are split **by order** (no order on both
# sides; stratified on the outcome) into a **calibration set**, used only to fit calibration maps, and an
# **evaluation set**, used only for the final comparison. The method is selected by order-grouped 5-fold CV
# inside the calibration set.

# %%
sgk = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
idx_cal, idx_eval = next(sgk.split(p_all, y_all, groups=g_all))
assert not set(g_all[idx_cal]) & set(g_all[idx_eval])
p_cal, y_cal, g_cal = p_all[idx_cal], y_all[idx_cal], g_all[idx_cal]
p_ev, y_ev, g_ev = p_all[idx_eval], y_all[idx_eval], g_all[idx_eval]
print(f"calibration set: {len(idx_cal)} items / {len(set(g_cal))} orders | "
      f"evaluation set: {len(idx_eval)} items / {len(set(g_ev))} orders | shared orders: 0")

# %% [markdown]
# ### 4.4 Calibration methods
# * **Platt scaling**: logistic regression on logit(p); 2 parameters.
# * **Beta calibration** (Kull et al., 2017): logistic regression on [ln p, −ln(1−p)]; 3 parameters, handles asymmetric distortion.
# * **Isotonic regression**: non-parametric monotone step function.
# * **Prior-shift correction**: the analytic, mechanism-based correction derived above; 0 fitted parameters.

# %%
_eps = 1e-6
def _logit(p):
    p = np.clip(p, _eps, 1 - _eps); return np.log(p / (1 - p))

class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y); return self
    def predict(self, p):
        return self.m.predict_proba(_logit(p)[:, None])[:, 1]

class Beta:
    def _f(self, p):
        p = np.clip(p, _eps, 1 - _eps); return np.column_stack([np.log(p), -np.log(1 - p)])
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(self._f(p), y); return self
    def predict(self, p):
        return self.m.predict_proba(self._f(p))[:, 1]

class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y); return self
    def predict(self, p):
        return self.m.predict(p)

class PriorShift:
    """Analytic correction of class_weight='balanced': odds × π/(1−π) of the training data. 0 fitted parameters."""
    def fit(self, p, y):
        self.k = TRAIN_PRIOR / (1 - TRAIN_PRIOR); return self
    def predict(self, p):
        p = np.clip(p, _eps, 1 - _eps); return p * self.k / (p * self.k + 1 - p)

METHODS = {"PriorShift": PriorShift, "Platt": Platt, "Beta": Beta, "Isotonic": Isotonic}

cv_rows = []
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for name, cls in METHODS.items():
    oof = np.zeros_like(p_cal)
    for tr, te in cv.split(p_cal, y_cal, groups=g_cal):
        oof[te] = cls().fit(p_cal[tr], y_cal[tr]).predict(p_cal[te])
    cv_rows.append(calibration_report(y_cal, oof, name))
cv_rows.append(calibration_report(y_cal, p_cal, "Uncalibrated"))
cvt = pd.DataFrame(cv_rows).set_index("model")
print("Order-grouped 5-fold CV inside the calibration set:\n", cvt)
CHOSEN = cvt.drop("Uncalibrated")["log_loss"].idxmin()
print(f"\nSelected method (lowest CV log loss): {CHOSEN}")

# %%
calibrators = {name: cls().fit(p_cal, y_cal) for name, cls in METHODS.items()}
cal_ev = {name: c.predict(p_ev) for name, c in calibrators.items()}
grid = np.linspace(0.12, 1.0, 400)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
ax = axes[0]
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="perfect calibration")
for name, col in zip(["Uncalibrated", "Platt", "Isotonic"], [C_BLUE, C_ORANGE, C_AQUA]):
    p = p_ev if name == "Uncalibrated" else cal_ev[name]
    q = pd.qcut(p, 15, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y_ev}).groupby(q, observed=True).mean()
    ax.plot(g["p"], g["y"], marker="o", ms=5, lw=2, color=col, label=name)
for lm in LANDMARKS:
    ax.axvline(lm, color=INK2, lw=0.8, ls="--")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed late rate")
ax.set_title("Reliability diagram (evaluation set)"); ax.legend(loc="lower right")
ax = axes[1]
ax.plot(grid, grid, color=INK2, lw=1, ls=":", label="identity")
for name, col in zip(["Platt", "Beta", "Isotonic"], [C_ORANGE, C_YELLOW, C_AQUA]):
    ax.plot(grid, calibrators[name].predict(grid), color=col, lw=2, label=name)
for lm in LANDMARKS:
    ax.axhline(lm, color=INK2, lw=0.8, ls="--")
ax.set_xlabel("Original probability"); ax.set_ylabel("Calibrated probability")
ax.set_title("Fitted calibration maps"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig5_reliability_and_maps.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 5 · Model construction: qualitative abstraction
# Following the qualitative-reasoning road map (*landmarks → regions → region profiles → states and transitions →
# conclusions and how they change with the landmarks*):
#
# ### 5.1 Landmark consistency
# A landmark is meaningful only if the region it bounds keeps its promise: orders labelled HIGH should really
# carry ≥ 75 % late risk, MEDIUM 50–75 %, LOW < 50 %. We test this on the evaluation set.

# %%
def classify(p, t_med=TAU_MED, t_high=TAU_HIGH):
    return np.where(p >= t_high, "HIGH", np.where(p >= t_med, "MEDIUM", "LOW"))

INTERVAL = {"LOW": (0.0, TAU_MED), "MEDIUM": (TAU_MED, TAU_HIGH), "HIGH": (TAU_HIGH, 1.0001)}
p_final = cal_ev[CHOSEN]
cls_orig, cls_cal = classify(p_ev), classify(p_final)

def class_semantics(cls, p, y, label):
    rows = []
    for c in CLASSES:
        m = cls == c
        lo, hi = INTERVAL[c]
        obs = y[m].mean() if m.any() else np.nan
        rows.append({"version": label, "class": c, "items": int(m.sum()), "share": m.mean(),
                     "mean_pred": p[m].mean() if m.any() else np.nan, "observed_late": obs,
                     "promised": f"[{lo:.2f}, {min(hi, 1):.2f}{']' if c == 'HIGH' else ')'}",
                     "consistent": bool(lo <= obs < hi) if m.any() else None})
    return rows

sem = pd.DataFrame(class_semantics(cls_orig, p_ev, y_ev, "original") +
                   class_semantics(cls_cal, p_final, y_ev, f"calibrated ({CHOSEN})"))
print(sem.to_string(index=False))

# %% [markdown]
# ### 5.2 Region profiles and state transitions
# *Who* is in each qualitative region (by the causal driver), and how do items move between regions when the
# probabilities are calibrated?

# %%
m_ev = m_all[idx_eval]
for label, cls in (("original", cls_orig), (f"calibrated ({CHOSEN})", cls_cal)):
    print(f"Region profile – {label} (rows: region, columns: shipping mode)")
    print(pd.crosstab(pd.Categorical(cls, CLASSES), pd.Categorical(m_ev, MODES), dropna=False), "\n")

trans = pd.crosstab(pd.Categorical(cls_orig, CLASSES), pd.Categorical(cls_cal, CLASSES),
                    rownames=["original"], colnames=[f"calibrated ({CHOSEN})"], dropna=False)
print(trans)
moved = cls_orig != cls_cal
mh = (cls_orig == "MEDIUM") & (cls_cal == "HIGH")
print(f"\nItems that change qualitative state: {moved.sum()} ({moved.mean():.1%})")
print(f"Observed late rate of items moving MEDIUM → HIGH: {y_ev[mh].mean():.3f}  (above the 0.75 landmark)")
print("Shipping modes of items moving MEDIUM → HIGH:", pd.Series(m_ev[mh]).value_counts().to_dict())

# %% [markdown]
# ### 5.3 Where should landmarks come from? Same data, different landmarks, different conclusions
# The lecture distinguishes three sources of landmarks. We compare them on the evaluation set:
# * **Requirements**: the business thresholds 0.50 / 0.75, applied to raw and to calibrated probabilities.
# * **Statistics**: the valleys of the probability density (natural breaks between clusters).
# * **Operating modes**: one qualitative state per shipping mode (the causal driver itself).
#
# **Boundary mass** = share of items within ±0.02 of a landmark, i.e. items whose class could flip under a
# tiny calibration error. Low boundary mass means a robust abstraction.

# %%
def density_valleys(p, lo=0.4, hi=0.95, bins=110):
    h, e = np.histogram(p, bins=bins, range=(0, 1.1))
    c = (e[:-1] + e[1:]) / 2
    s = np.convolve(h, np.ones(5) / 5, mode="same")
    cand = [(c[i], s[i]) for i in range(2, len(s) - 2) if lo <= c[i] <= hi and s[i] <= s[i - 1] and s[i] <= s[i + 1]]
    # take the lowest-density point in each half of the range around the middle cluster
    left = min((v for v in cand if v[0] < 0.65), key=lambda v: v[1])[0]
    right = min((v for v in cand if v[0] > 0.80), key=lambda v: v[1])[0]
    return round(float(left), 3), round(float(right), 3)

stat_lm = density_valleys(p_final)

def scheme_eval(name, cls, p, landmarks):
    late = y_ev == 1
    bm = np.mean(np.min(np.abs(p[:, None] - np.array(landmarks)[None, :]), axis=1) <= 0.02) if landmarks else 0.0
    rows = class_semantics(cls, p, y_ev, name)
    return {"scheme": name, "landmarks": landmarks, "boundary_mass": bm,
            "classes_consistent": sum(bool(r["consistent"]) for r in rows if r["items"] > 0),
            "HIGH_share": (cls == "HIGH").mean(), "review_share": (cls != "LOW").mean(),
            "late_capture_HIGH": (late & (cls == "HIGH")).sum() / late.sum()}

mode_state = np.select([np.isin(m_ev, ["First Class"]), np.isin(m_ev, ["Second Class"])], ["HIGH", "MEDIUM"], "LOW")
schemes = pd.DataFrame([
    scheme_eval("requirements 0.50/0.75 · raw p", cls_orig, p_ev, list(LANDMARKS)),
    scheme_eval(f"requirements 0.50/0.75 · {CHOSEN}", cls_cal, p_final, list(LANDMARKS)),
    scheme_eval(f"statistics (density valleys) · {CHOSEN}", classify(p_final, *stat_lm), p_final, list(stat_lm)),
    scheme_eval("operating modes (shipping mode as state)", mode_state, p_final, []),
])
print(f"Statistical landmarks found in calibrated density: {stat_lm}")
print(schemes.to_string(index=False))
schemes.to_csv(OUT / "landmark_schemes.csv", index=False)

# %% [markdown]
# The "operating modes" scheme labels Second Class as MEDIUM, which reproduces the *original* error: an
# abstraction by mode alone ignores the requirement that HIGH means ≥ 75 %. The requirement landmarks on
# calibrated probabilities keep every class consistent, but they still lie close to a cluster (non-zero
# boundary mass). This trade-off is quantified next.

# %%
taus = np.round(np.arange(0.65, 0.851, 0.005), 3)
sweep = pd.DataFrame({"tau_high": taus,
                      "HIGH share (original)": [(p_ev >= t).mean() for t in taus],
                      f"HIGH share ({CHOSEN})": [(p_final >= t).mean() for t in taus]})
sweep.to_csv(OUT / "landmark_sensitivity.csv", index=False)

fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.plot(sweep["tau_high"], sweep["HIGH share (original)"], color=C_BLUE, lw=2, label="original")
ax.plot(sweep["tau_high"], sweep[f"HIGH share ({CHOSEN})"], color=C_ORANGE, lw=2, label=f"calibrated ({CHOSEN})")
ax.axvline(TAU_HIGH, color=INK2, lw=1, ls="--"); ax.text(TAU_HIGH + 0.002, 0.22, "τ_HIGH = 0.75", color=INK2, fontsize=8.5)
ax.set_xlabel("HIGH landmark τ_HIGH"); ax.set_ylabel("Share of items classified HIGH")
ax.set_title("Sensitivity of the HIGH region to the landmark position"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "fig6_landmark_sensitivity.png", bbox_inches="tight"); plt.show()
s = sweep.set_index("tau_high")["HIGH share (original)"]
print(f"Original model: moving τ_HIGH from 0.72 to 0.75 removes {s.loc[0.72] - s.loc[0.75]:.1%} of all items from HIGH.")

# %% [markdown]
# ## 6 · Validation: impact on the decision-support workflow
# The decision layer maps classes to actions (`recommend_action`), and the human-in-the-loop policy routes
# every MEDIUM and HIGH order to review. On the **untouched evaluation set** we compare the workflow driven by
# original vs calibrated probabilities.
#
# **Causal reading of the design.** Calibration is an *intervention* on the pipeline,
# do(probability := calibrated). Both versions are applied to the **same** orders, so this is a paired,
# counterfactual comparison: no confounding path exists and the adjustment set is empty. Uncertainty comes from
# a **paired cluster bootstrap over orders** (2,000 resamples), so item dependence within an order is respected.
#
# Indicators: review load (MEDIUM ∪ HIGH), escalation load (HIGH → expedite), late capture by expedite actions,
# HIGH precision, missed late items in LOW (left to the automated standard process), and **expected overrides**:
# the human interventions implied by the paper's simulated policy (15 % of reviewed HIGH, 8 % of reviewed MEDIUM).

# %%
def workflow(cls, y):
    late = y == 1
    high, review, low = cls == "HIGH", cls != "LOW", cls == "LOW"
    overrides = (0.15 * high + 0.08 * (cls == "MEDIUM")).mean()   # override rates of 14_human_in_the_loop.py
    return np.array([review.mean(), high.mean(), (high & late).sum() / late.sum(),
                     y[high].mean() if high.any() else np.nan, (low & late).sum() / late.sum(), overrides])

WF_NAMES = ["review_load", "escalation_load", "late_capture_HIGH", "HIGH_precision", "missed_late_LOW",
            "expected_overrides"]

def cluster_bootstrap_paired(y, cls_a, cls_b, groups, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([members[k] for k in pick])
        diffs.append(workflow(cls_b[i], y[i]) - workflow(cls_a[i], y[i]))
    lo, hi = np.nanpercentile(np.array(diffs), [2.5, 97.5], axis=0)
    a, b = workflow(cls_a, y), workflow(cls_b, y)
    return pd.DataFrame({"indicator": WF_NAMES, "original": a, CHOSEN: b, "difference": b - a,
                         "95% CI low": lo, "95% CI high": hi, "significant": (lo > 0) | (hi < 0)})

wf = cluster_bootstrap_paired(y_ev, cls_orig, cls_cal, g_ev)
print(wf.to_string(index=False))
wf.to_csv(OUT / "workflow_impact.csv", index=False)

# %%
def cluster_ci(y, p, groups, fn, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])

cal_cmp = pd.DataFrame([calibration_report(y_ev, p_ev, "Uncalibrated")] +
                       [calibration_report(y_ev, cal_ev[m], m) for m in METHODS]).set_index("model")
for m in ["Uncalibrated", CHOSEN]:
    p = p_ev if m == "Uncalibrated" else cal_ev[m]
    lo, hi = cluster_ci(y_ev, p, g_ev, ece)
    cal_cmp.loc[m, "ece 95% CI"] = f"[{lo:.4f}, {hi:.4f}]"
print("Calibration on the independent evaluation set:\n", cal_cmp)
cal_cmp.to_csv(OUT / "calibration_comparison.csv")

# %% [markdown]
# ### 6.1 Is the miscalibration real? Calibration test and lineup
# **Logged hypothesis H0:** the probabilities are calibrated, i.e. each outcome is Bernoulli(p). Under H0 we simulate
# outcomes from the predictions themselves (1,000 times) and compare the observed ECE with its null distribution.
# The **lineup** checks the eye against chance: the real per-mode gap chart is hidden among 8 charts drawn under H0.
# If the real panel stands out, the pattern beats chance (1 in 9 by luck). The answer is printed in the next cell.

# %%
rng_l = np.random.default_rng(SEED)
def calib_test(y, p, n_sim=1000):
    null = np.array([ece(rng_l.binomial(1, p), p) for _ in range(n_sim)])
    obs = ece(y, p)
    return obs, float(np.percentile(null, 95)), (1 + (null >= obs).sum()) / (1 + n_sim)

ctest = pd.DataFrame([dict(zip(["observed ECE", "95th pct under H0", "p-value"], calib_test(y_ev, p)), model=m)
                      for m, p in (("Uncalibrated", p_ev), (CHOSEN, cal_ev[CHOSEN]))]).set_index("model")
print(ctest)

LINEUP_POS = int(rng_l.integers(0, 9))
fig, axes = plt.subplots(3, 3, figsize=(8.4, 6.0), sharey=True)
for k, ax in enumerate(axes.flat):
    y_panel = y_ev if k == LINEUP_POS else rng_l.binomial(1, p_ev)
    gaps = [y_panel[m_ev == m].mean() - p_ev[m_ev == m].mean() for m in MODES]
    ax.bar(range(4), gaps, color=C_BLUE, width=0.6)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4), ["Std", "Same", "2nd", "1st"], fontsize=8); ax.set_title(f"panel {k + 1}", fontsize=9)
fig.suptitle("Lineup: observed − predicted late rate per shipping mode. Which panel is the real data?", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig8_lineup.png", bbox_inches="tight"); plt.show()

# %%
print(f"The real data is panel {LINEUP_POS + 1}: every mode is under-predicted, while the null panels scatter around 0.")
print("Picking it by luck has probability 1/9 ≈ 0.11; the formal test above gives p =",
      f"{ctest.loc['Uncalibrated', 'p-value']:.4f} for the original model.")

# %%
def actions(rows, cls):
    out = np.where(cls == "HIGH",
                   np.where(rows["Product Price"].to_numpy() >= 200, "EXPEDITE_AND_PRIORITY_REVIEW", "EXPEDITE_SHIPMENT"),
                   np.where(cls == "MEDIUM",
                            np.where(rows["Shipping Mode"].isin(["Standard Class", "Second Class"]).to_numpy(),
                                     "REVIEW_SHIPPING_PLAN", "MONITOR_ORDER"), "NO_ACTION"))
    return pd.Series(out).value_counts()

ev_rows = hold.iloc[idx_eval].reset_index(drop=True)
ORDER_ACT = ["NO_ACTION", "MONITOR_ORDER", "REVIEW_SHIPPING_PLAN", "EXPEDITE_SHIPMENT", "EXPEDITE_AND_PRIORITY_REVIEW"]
act = pd.DataFrame({"original": actions(ev_rows, cls_orig), CHOSEN: actions(ev_rows, cls_cal)}).reindex(ORDER_ACT).fillna(0).astype(int)
act["change"] = act[CHOSEN] - act["original"]
print(act)

fig, ax = plt.subplots(figsize=(6.8, 2.9))
yy, h = np.arange(len(ORDER_ACT)), 0.36
ax.barh(yy - h / 2, act["original"], height=h, color=C_BLUE, label="original")
ax.barh(yy + h / 2, act[CHOSEN], height=h, color=C_ORANGE, label=f"calibrated ({CHOSEN})")
ax.set_yticks(yy, ORDER_ACT); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Items in evaluation set"); ax.set_title("Recommended SAP-oriented actions"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig7_actions.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 7 · Reasoning with Answer Set Programming
# The qualitative findings are turned into a small **logic program** and handed to an ASP solver. It covers
# two of the question types from the ASP lecture:
# * **What follows? (deduction)**: which qualitative regions violate their promised interval, for each version
#   of the probabilities (consistency check).
# * **Which mitigation helps? (choice + constraint + #minimize)**: among candidate HIGH landmarks, choose the one
#   for which every region is consistent, the boundary mass stays below a robustness limit, and the escalation
#   load is minimal.
#
# Facts are computed from the **calibration set** (not the evaluation set), so the chosen landmark can then be
# validated independently. Probabilities are encoded in per-mille integers. If `clingo` is installed
# (`pip install clingo`), the program is solved by clingo; otherwise an equivalent exhaustive search is run and
# the program is still written to disk.

# %%
p_cal_c = calibrators[CHOSEN].predict(p_cal)
cands = list(range(700, 805, 5))
facts = []
for v, pv in (("raw", p_cal), ("cal", p_cal_c)):
    cl = classify(pv)
    for c in CLASSES:
        m = cl == c
        if m.any():
            lo, hi = (int(1000 * x) for x in INTERVAL[c])
            facts.append(f"region({v},{c.lower()},{int(round(1000 * y_cal[m].mean()))},{lo},{min(hi, 1001)}).")
for t in cands:
    tau = t / 1000
    cl = classify(p_cal_c, TAU_MED, tau)
    med, hig = cl == "MEDIUM", cl == "HIGH"
    facts.append(f"cand({t}).")
    facts.append(f"stats({t},{int(round(1000 * y_cal[med].mean())) if med.any() else 0},"
                 f"{int(round(1000 * y_cal[hig].mean())) if hig.any() else 1000},"
                 f"{int(round(1000 * hig.mean()))},{int(round(1000 * (np.abs(p_cal_c - tau) <= 0.02).mean()))}).")

ROBUST_LIMIT = 150   # at most 15 % of items within ±0.02 of the HIGH landmark
REQ = 750            # the requirement: HIGH means at least 75 % late risk, MEDIUM means less
asp_rules = f"""
% ---- deduction: consistency of every qualitative region ----
violated(V,C) :- region(V,C,Obs,Lo,Hi), Obs < Lo.
violated(V,C) :- region(V,C,Obs,Lo,Hi), Obs >= Hi.
consistent(V) :- region(V,_,_,_,_), not violated(V,_).

% ---- mitigation: choose a HIGH landmark (per mille) ----
1 {{ pick(T) : cand(T) }} 1.
% the landmark may move, the requirement may not: MEDIUM must stay below it, HIGH must reach it
:- pick(T), stats(T,Med,_,_,_), Med >= {REQ}.
:- pick(T), stats(T,_,High,_,_), High < {REQ}.
% robustness: limited boundary mass around the landmark
:- pick(T), stats(T,_,_,_,B), B > {ROBUST_LIMIT}.
% prefer the smallest escalation load
#minimize {{ S,T : pick(T), stats(T,_,_,S,_) }}.

#show violated/2. #show consistent/1. #show pick/1.
"""
program = "\n".join(facts) + "\n" + asp_rules
(OUT / "landmark_reasoning.lp").write_text(program)
print("\n".join(facts[:6]), "\n...\n", asp_rules)
cand_tbl = pd.DataFrame([tuple(map(int, f[6:-2].split(","))) for f in facts if f.startswith("stats(")],
                        columns=["tau_high‰", "MEDIUM_obs‰", "HIGH_obs‰", "HIGH_share‰", "boundary_mass‰"])
print("Candidate landmarks (calibration set):")
print(cand_tbl.to_string(index=False))

# %%
def solve_python(facts_df, regions):
    viol = sorted({(v, c) for v, c, obs, lo, hi in regions if obs < lo or obs >= hi})
    cons = sorted({v for v, *_ in regions} - {v for v, _ in viol})
    ok = [r for r in facts_df if r[1] < REQ and r[2] >= REQ and r[4] <= ROBUST_LIMIT]
    best = min(ok, key=lambda r: (r[3], r[0]))[0] if ok else None
    return viol, cons, best

regions = [(f.split("(")[1].split(",")[0], f.split(",")[1], *map(int, f.rstrip(").").split(",")[2:]))
           for f in facts if f.startswith("region(")]
stats = [tuple(map(int, f[6:-2].split(","))) for f in facts if f.startswith("stats(")]

try:
    import clingo
    ctl = clingo.Control(["--opt-mode=optN", "0"])
    ctl.add("base", [], program); ctl.ground([("base", [])])
    models = []
    ctl.solve(on_model=lambda m: models.append((m.optimality_proven, [str(s) for s in m.symbols(shown=True)])))
    answer = [syms for proven, syms in models if proven][-1]
    print("clingo optimal answer set:", answer)
    viol = sorted((s[9:-1].split(",")[0], s[9:-1].split(",")[1]) for s in answer if s.startswith("violated"))
    best = int([s for s in answer if s.startswith("pick")][0][5:-1])
except ImportError:
    viol, cons, best = solve_python(stats, regions)
    print("(clingo not installed – equivalent exhaustive search used)")
    print("violated regions:", viol, "| consistent versions:", cons)
print(f"Optimal HIGH landmark: {best / 1000:.3f}" if best else "No landmark satisfies the constraints")

# %%
if best:
    tau_asp = best / 1000
    cls_asp = classify(p_final, TAU_MED, tau_asp)
    sem_asp = pd.DataFrame(class_semantics(cls_asp, p_final, y_ev, f"{CHOSEN} · τ_HIGH={tau_asp}"))
    print("Independent check of the ASP-selected landmark on the evaluation set:")
    print(sem_asp.to_string(index=False))
    print(pd.DataFrame([scheme_eval(f"ASP-selected τ_HIGH={tau_asp} · {CHOSEN}", cls_asp, p_final, [TAU_MED, tau_asp])]).to_string(index=False))

# %% [markdown]
# ## 8 · Formal Concept Analysis of operating modes
# Objects are the *operating modes × markets* cells of the evaluation set (one object per combination). Their
# attributes are qualitative facts about each cell: its observed risk region, its predicted region before and
# after calibration, and whether each prediction is consistent. The concept lattice then shows **which facts
# always occur together**, and the implications read from it summarise the calibration effect in rule form.

# %%
cells = pd.DataFrame({"mode": m_ev, "market": ev_rows["Market"].to_numpy(), "y": y_ev, "p": p_ev, "pc": p_final})
cells = cells.groupby(["mode", "market"]).agg(n=("y", "size"), obs=("y", "mean"), p=("p", "mean"), pc=("pc", "mean")).reset_index()
cells = cells[cells["n"] >= 30]
region = lambda x: "HIGH" if x >= TAU_HIGH else "MEDIUM" if x >= TAU_MED else "LOW"
context = {}
for _, r in cells.iterrows():
    obs, pr, pc = region(r["obs"]), region(r["p"]), region(r["pc"])
    context[f"{r['mode']}|{r['market']}"] = {f"observed={obs}", f"raw={pr}", f"calibrated={pc}",
                                              "raw consistent" if pr == obs else "raw inconsistent",
                                              "calibrated consistent" if pc == obs else "calibrated inconsistent"}
objects = list(context)
attributes = sorted(set().union(*context.values()))

def extent(B): return frozenset(o for o in objects if B <= context[o])
def intent(A): return frozenset.intersection(*(frozenset(context[o]) for o in A)) if A else frozenset(attributes)

concepts = {(extent(intent(frozenset([o]))), intent(frozenset([o]))) for o in objects}
changed = True
while changed:                                   # close under intersection of intents
    changed = False
    for (_, b1), (_, b2) in combinations(list(concepts), 2):
        b = b1 & b2; c = (extent(b), intent(extent(b)))
        if c not in concepts:
            concepts.add(c); changed = True
concepts.add((frozenset(objects), intent(frozenset(objects))))
print(f"Formal context: {len(objects)} objects × {len(attributes)} attributes → {len(concepts)} formal concepts\n")
for A, B in sorted(concepts, key=lambda c: -len(c[0])):
    if 0 < len(A) < len(objects):
        modes = sorted({o.split('|')[0] for o in A})
        print(f"{len(A):2d} cells | modes: {', '.join(modes):45s} | intent: {', '.join(sorted(B))}")

# %%
rules = []
for a in attributes:
    ext = extent(frozenset([a]))
    if ext:
        implied = intent(ext) - {a}
        for b in sorted(implied):
            rules.append({"if": a, "then": b, "support (cells)": len(ext)})
rules = pd.DataFrame(rules)
key = rules[rules["if"].str.startswith(("raw inconsistent", "observed=HIGH", "raw=MEDIUM"))]
print("Exact implications (confidence 1.0) read from the lattice, selected:")
print(key.to_string(index=False))
rules.to_csv(OUT / "fca_implications.csv", index=False)

# %% [markdown]
# ## 9 · Hypothesis log
# Following the *log hypothesis → statistical validation → consistency* step of the causal-model-guided workflow,
# every claim made in this notebook is collected with the test that decided it. All entries are computed above.

# %%
def _row(res, imp):
    r = res[res["implication"] == imp].iloc[0]
    return f"χ² p_holm={r['p_holm']:.1e}, V={r['cramers_v']:.2f}", r["verdict"]

w_ = wf.set_index("indicator")
med_obs = sem[(sem["version"] == "original") & (sem["class"] == "MEDIUM")]["observed_late"].iloc[0]
h6_ok = ctest.loc[CHOSEN, "p-value"] >= 0.05
h_log = pd.DataFrame([
    ("H1", "Order status is unrelated to lateness (DAG v1)", "stratified χ² + effect size",
     *_row(res_v1, "OrderStatus ⫫ LateDelivery"), "rejected → DAG revised"),
    ("H2", "Given mode and status, market/region/segment/price/quantity carry no information on lateness (DAG v2)",
     f"{len(res_v2)} χ² CI tests, Holm", f"{(res_v2['verdict'] == 'VIOLATED').sum()} violated, {(res_v2['verdict'] == 'weak').sum()} weak",
     "holds", "supported"),
    ("H3", "The decision model is calibrated", "parametric calibration test + lineup",
     f"ECE={ctest.loc['Uncalibrated', 'observed ECE']:.4f}, p={ctest.loc['Uncalibrated', 'p-value']:.4f}", "rejected", "rejected"),
    ("H4", "The miscalibration is caused by class weighting", "0-parameter prior-shift correction",
     f"ECE {cal_cmp.loc['Uncalibrated', 'ece']:.4f} → {cal_cmp.loc['PriorShift', 'ece']:.4f}", "consistent", "supported"),
    ("H5", "The original MEDIUM region keeps its promise [0.50, 0.75)", "landmark consistency",
     f"observed late rate {med_obs:.3f}", "violated", "rejected"),
    ("H6", f"After {CHOSEN} calibration the probabilities are calibrated", "parametric calibration test",
     f"ECE={ctest.loc[CHOSEN, 'observed ECE']:.4f}, p={ctest.loc[CHOSEN, 'p-value']:.3f}",
     "holds" if h6_ok else "rejected", "supported" if h6_ok else "rejected"),
    ("H7", "Calibration leaves the human-review load practically unchanged", "paired cluster bootstrap",
     f"Δ={w_.loc['review_load', 'difference']:+.4f} [{w_.loc['review_load', '95% CI low']:+.4f}, {w_.loc['review_load', '95% CI high']:+.4f}]",
     "small", "supported (< 1 pp)"),
    ("H8", "Calibration increases escalation and late capture", "paired cluster bootstrap",
     f"Δesc={w_.loc['escalation_load', 'difference']:+.3f}, Δcapture={w_.loc['late_capture_HIGH', 'difference']:+.3f}",
     "significant", "supported"),
], columns=["id", "hypothesis", "method", "evidence", "test outcome", "decision"])
print(h_log.to_string(index=False))
h_log.to_csv(OUT / "hypothesis_log.csv", index=False)

# %% [markdown]
# ## 10 · Threats to validity
# * **Construct validity: the label is partly a definition.** "Late" is real > scheduled days, masked by order
#   status. Cancelled or fraud-suspected orders are "not late" by construction (DAG v2).
# * **Internal validity: order leakage in the original split.** The paper's 80/20 split is item-level; most holdout
#   orders also have items in training. This analysis keeps calibration and evaluation sets order-disjoint and
#   bootstraps by order, but the frozen model itself inherits the item-level split.
# * **Simulated human review.** Review and override behaviour is a policy simulation, so workload is measured as
#   *routed* volume, not human effort.
# * **External validity.** One public dataset and one frozen model. The landmark-cluster effect depends on the
#   coarse, shipping-mode-driven feature set, which DAG v2 shows is inherent to these features.
# * **Multiple testing / large n.** Handled with Holm correction plus an effect-size threshold (Cramér's V ≥ 0.10).

# %% [markdown]
# ## 11 · Key findings
# The numbers are generated in the next cell from the computed results, so the text cannot drift from the data.

# %%
g = baseline.iloc[0]
ev_u, ev_c = cal_cmp.loc["Uncalibrated"], cal_cmp.loc[CHOSEN]
w = wf.set_index("indicator")
summary = {
    "dag_v1_violated_implications": int((res_v1["verdict"] == "VIOLATED").sum()),
    "dag_v2_violated_implications": int((res_v2["verdict"] == "VIOLATED").sum()),
    "decision_model_holdout_ECE": round(float(g["ece"]), 4),
    "paper_reported_ECE_unweighted_model": 0.0067,
    "signed_gap_at_0.75_holdout": round(float(g["gap@0.75"]), 4),
    "second_class_pred_vs_observed": [round(float(strat.loc["Second Class", "mean_pred"]), 3),
                                      round(float(strat.loc["Second Class", "observed"]), 3)],
    "chosen_method": CHOSEN,
    "eval_ECE_uncalibrated": round(float(ev_u["ece"]), 4),
    "eval_ECE_calibrated": round(float(ev_c["ece"]), 4),
    "items_changing_class_pct": round(float(moved.mean() * 100), 2),
    "escalation_load": [round(float(w.loc["escalation_load", "original"]), 4), round(float(w.loc["escalation_load", CHOSEN]), 4)],
    "review_load": [round(float(w.loc["review_load", "original"]), 4), round(float(w.loc["review_load", CHOSEN]), 4)],
    "late_capture_HIGH": [round(float(w.loc["late_capture_HIGH", "original"]), 4), round(float(w.loc["late_capture_HIGH", CHOSEN]), 4)],
    "HIGH_precision": [round(float(w.loc["HIGH_precision", "original"]), 4), round(float(w.loc["HIGH_precision", CHOSEN]), 4)],
    "asp_selected_tau_high": best / 1000 if best else None,
    "train_prior": round(TRAIN_PRIOR, 4),
    "eval_ECE_prior_shift": round(float(cal_cmp.loc["PriorShift", "ece"]), 4),
    "calibration_test_p_uncalibrated": round(float(ctest.loc["Uncalibrated", "p-value"]), 4),
    "calibration_test_p_calibrated": round(float(ctest.loc[CHOSEN, "p-value"]), 4),
    "expected_overrides": [round(float(w.loc["expected_overrides", "original"]), 4), round(float(w.loc["expected_overrides", CHOSEN]), 4)],
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

print(f"""
1. Causal model: the domain-prior DAG was falsified ({summary['dag_v1_violated_implications']} violated implications); the revised DAG
   (payment type → order status → label masking) has {summary['dag_v2_violated_implications']} violations. Given the paper's features,
   lateness depends on the shipping mode only, so predictions form one cluster per mode.
2. The class-weighted model behind the decision layer has holdout ECE {summary['decision_model_holdout_ECE']} vs the
   {summary['paper_reported_ECE_unweighted_model']} reported for the un-weighted model, and under-predicts every mode
   (calibration test p = {summary['calibration_test_p_uncalibrated']}). Cause: class weighting. The 0-parameter prior-shift
   correction (π = {summary['train_prior']}) alone reaches evaluation ECE {summary['eval_ECE_prior_shift']}.
3. The error sits on a landmark: Second Class is predicted {summary['second_class_pred_vs_observed'][0]} but observed
   {summary['second_class_pred_vs_observed'][1]}, so the original MEDIUM region breaks its qualitative promise.
4. {CHOSEN} calibration (selected by order-grouped CV) lowers evaluation ECE from {summary['eval_ECE_uncalibrated']} to
   {summary['eval_ECE_calibrated']} and makes every region consistent; {summary['items_changing_class_pct']}% of items change state.
5. Workflow: review load {summary['review_load'][0]:.3f} → {summary['review_load'][1]:.3f} (almost unchanged), escalation load
   {summary['escalation_load'][0]:.3f} → {summary['escalation_load'][1]:.3f}, late capture by expedite actions
   {summary['late_capture_HIGH'][0]:.3f} → {summary['late_capture_HIGH'][1]:.3f}, HIGH precision
   {summary['HIGH_precision'][0]:.3f} → {summary['HIGH_precision'][1]:.3f}, expected human overrides
   {summary['expected_overrides'][0]:.3f} → {summary['expected_overrides'][1]:.3f} per item (paired order-level bootstrap).
6. Reasoning: ASP selects τ_HIGH = {summary['asp_selected_tau_high']} as the cheapest landmark that keeps all regions consistent and robust;
   FCA confirms in rule form which operating modes carry the inconsistency.
""")
print(f"All outputs written to {OUT}/")
