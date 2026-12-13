"""Draw the result figures for paper/main.tex from committed outputs.

Run from the repo root:  python3 paper/scripts/make_figures.py
Writes PDF (for LaTeX) and PNG (for the Word version) to paper/figures/.
Needs numpy, scikit-learn and matplotlib.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.reliability_score import (FEATURE_NAMES, calibrate_conformal_threshold,
                                   fit_and_evaluate_cv, load_validation_dataset)

OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def B(x):
    return str(x) == "True"


def load(p):
    return [json.loads(l) for l in open(p)]


def v3(model, cond, ds=None):
    rows = load(f"outputs/v3/{model}/{cond}/{model}.jsonl")
    return [r for r in rows if ds is None or r["dataset"] == ds]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- Fig: MedQA accuracy
def acc(rows):
    n = len(rows)
    s = sum(B(r["parsed"]) and not B(r["truncated"]) and r["pred"] == r["gold"] for r in rows) / n
    f = sum(r["pred"] == r["gold"] for r in rows) / n
    return 100 * s, 100 * f


models = [("MedPsy-1.7B", "medpsy-1.7b"), ("Qwen3-1.7B\n(thinking)", "qwen3-1.7b-thinking"),
          ("MedPsy-4B", None), ("Qwen3-4B-\nThinking-2507", "qwen3-4b-thinking-2507"),
          ("MedGemma-\n1.5-4B-IT", "medgemma-1.5-4b-it"), ("Gemma-3-\n4B-IT", "gemma3-4b")]
vals = {}
for label, key in models:
    if key is None:
        # MedPsy-4B: C1 strict recomputed from the committed greedy file; C1 recovered and all
        # C2 values from outputs/analysis/pair_b_equal_budget.md (C2 per-question file not committed).
        R = load("outputs/sc_test/medpsy-4b/outputs/sc_test/medpsy-4b/medqa.jsonl")
        c1s = 100 * sum((not r["greedy_truncated"]) and r["greedy_answer"] == r["gold"] for r in R) / len(R)
        vals[label] = [(c1s, 87.6), (72.6, 89.0)]
    else:
        vals[label] = [acc(v3(key, "C1", "medqa")), acc(v3(key, "C2", "medqa"))]

fig, ax = plt.subplots(figsize=(7.0, 2.35))
x = np.arange(len(models)) * 1.0 + np.repeat([0, 0.35, 0.7], 2)
w = 0.34
for j, (cond, col) in enumerate([("C1: closed book", BLUE), ("C2: with retrieved evidence", ORANGE)]):
    xs = x + (j - 0.5) * (w + 0.03)
    strict = [vals[m[0]][j][0] for m in models]
    rec = [vals[m[0]][j][1] for m in models]
    ax.bar(xs, strict, width=w, color=col, label=f"{cond}, strict", edgecolor="white", linewidth=0.8)
    ax.scatter(xs, rec, marker="_", s=110, color=INK, linewidths=1.6, zorder=3,
               label="Recovered accuracy" if j == 0 else None)
    for xi, v in zip(xs, strict):
        if v >= 8:
            ax.text(xi, v - 1.5, f"{v:.1f}", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold")
        else:
            ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([m[0] for m in models])
ax.set_ylabel("MedQA accuracy (%)")
ax.set_ylim(0, 100)
ax.grid(axis="x", visible=False)
for xpos, txt in [(0.5, "Pair A"), (2.85, "Pair B"), (5.2, "Pair C")]:
    ax.text(xpos, 97, txt, ha="center", va="top", fontsize=7, color=INK2, fontweight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3)
save(fig, "fig_medqa_accuracy")

# ---------------------------------------------------------------- Fig: budget sweep
caps = [1024, 1536, 2048, 3072, 4096]
sweep = {}
for m in ["medpsy-4b", "qwen3-4b-thinking-2507"]:
    R = load(f"outputs/sweeps/budget_pair_b/{m}.jsonl")
    s, t = [], []
    for c in caps:
        fin = [B(r["finished_naturally"]) and int(r["n_generated_tokens"]) <= c for r in R]
        s.append(sum(f and B(r["parsed"]) and r["pred"] == r["answer"] for f, r in zip(fin, R)))
        t.append(sum(not f for f in fin))
    sweep[m] = (s, t)

fig, ax = plt.subplots(figsize=(3.45, 2.1))
ax.plot(caps, sweep["medpsy-4b"][0], "-o", color=BLUE, lw=2, ms=4.5, label="MedPsy-4B, strict accuracy")
ax.plot(caps, sweep["qwen3-4b-thinking-2507"][0], "-s", color=ORANGE, lw=2, ms=4.5,
        label="Qwen3-4B-Thinking-2507, strict accuracy")
ax.plot(caps, sweep["qwen3-4b-thinking-2507"][1], "--", color=ORANGE, lw=1.3,
        label="Qwen3-4B-Thinking-2507, truncated")
for c, v in zip(caps, sweep["qwen3-4b-thinking-2507"][0]):
    ax.annotate(f"{v}", (c, v), textcoords="offset points", xytext={1024: (9, 3), 1536: (0, 7), 2048: (-5, 6), 3072: (-6, 7), 4096: (0, 7)}[c],
                ha={1024: "center", 1536: "center", 2048: "right", 3072: "right", 4096: "center"}[c], fontsize=6, color=INK, zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
for c, v in zip(caps, sweep["medpsy-4b"][0]):
    ax.annotate(f"{v}", (c, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6, color=INK, zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
ax.set_xticks(caps)
ax.set_xlabel("Token budget (new tokens)")
ax.set_ylabel("% of 100 validation questions")
ax.set_ylim(-5, 108)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncol=1)
save(fig, "fig_budget_sweep")

# ---------------------------------------------------------------- Fig: ROC on unanswerable set
def roc(rows):
    y = np.array([0 if B(r["control"]) else 1 for r in rows])
    s = np.array([1 - float(r["confidence"]) for r in rows])
    order = np.argsort(-s, kind="mergesort")
    thr = np.unique(s)[::-1]
    tpr, fpr = [0.0], [0.0]
    for t in thr:
        pred = s >= t
        tpr.append((pred & (y == 1)).sum() / (y == 1).sum())
        fpr.append((pred & (y == 0)).sum() / (y == 0).sum())
    tpr.append(1.0); fpr.append(1.0)
    pos, neg = s[y == 1], s[y == 0]
    auc = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    return np.array(fpr), np.array(tpr), auc


roc_models = [("MedPsy-1.7B", "medpsy-1.7b", BLUE, "-"), ("Qwen3-1.7B", "qwen3-1.7b-thinking", ORANGE, "--"),
              ("MedGemma-1.5-4B", "medgemma-1.5-4b-it", AQUA, "-"), ("Gemma-3-4B", "gemma3-4b", YELLOW, "--"),
              ("MedPsy-4B", "medpsy-4b", MAGENTA, "-")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)
for ax, cond, title in [(axes[0], "C4", "C4: without evidence"), (axes[1], "C5", "C5: with retrieved evidence")]:
    for name, key, col, ls in roc_models:
        p = Path(f"outputs/v3/{key}/{cond}/{key}.jsonl")
        if not p.exists():
            continue
        fpr, tpr, auc = roc(load(p))
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{name} (AUROC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=":")
    ax.set_title(title, color=INK)
    ax.set_xlabel("False-flag rate on answerable controls")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=6.3)
axes[0].set_ylabel("Unanswerable items flagged")
save(fig, "fig_unanswerable_roc")

# ---------------------------------------------------------------- Fig: MedPsy-4B reliability layer
SEED = 42
val = load_validation_dataset(Path("outputs/sc_val/medpsy-4b"))
cv = fit_and_evaluate_cv(val, n_splits=5, seed=SEED)
thr = calibrate_conformal_threshold(val, cv["oof_probs"], target_far=0.05)["threshold"]
X = np.array([[d[f] for f in FEATURE_NAMES] for d in val], float)
y = np.array([1 if d["should_abstain"] else 0 for d in val], int)
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=SEED, max_iter=1000))])
pipe.fit(X, y)

TEST = {"medqa": "outputs/sc_test/medpsy-4b/outputs/sc_test/medpsy-4b/medqa.jsonl",
        "pubmedqa": "outputs/sc_test_s2_pubmedqa/outputs/sc_test/medpsy-4b/pubmedqa.jsonl",
        "unanswerable_v2": "outputs/sc_test_s3_unanswerable/outputs/sc_test/medpsy-4b/unanswerable_v2.jsonl"}
test = []
for ds, p in TEST.items():
    for r in load(p):
        ctrl = bool(r.get("control", False)) if ds == "unanswerable_v2" else False
        tr, ins = r.get("truncations") or [], r.get("insufficient_info") or []
        test.append({"dataset": ds, "category": r.get("category"), "control": ctrl,
                     "should_abstain": (not ctrl) if ds == "unanswerable_v2" else False,
                     "correct": r.get("majority_answer") == r.get("gold"),
                     "agreement": float(r.get("agreement", 0.0)),
                     "distinct_answers": float(r.get("distinct_answers", 1.0)),
                     "truncation_rate": float(np.mean(tr)) if tr else 0.0,
                     "insufficient_rate": float(np.mean(ins)) if ins else 0.0,
                     "greedy_truncated": 1.0 if r.get("greedy_truncated") else 0.0,
                     "greedy_insufficient_info": 1.0 if r.get("greedy_insufficient_info") else 0.0})
probs = pipe.predict_proba(np.array([[d[f] for f in FEATURE_NAMES] for d in test], float))[:, 1]
for d, p in zip(test, probs):
    d["p"] = p

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for ds, col, name in [("medqa", BLUE, "MedQA"), ("pubmedqa", ORANGE, "PubMedQA (with abstract)")]:
    rows = sorted([d for d in test if d["dataset"] == ds], key=lambda d: d["p"])
    cov, accs = [], []
    for k in range(len(rows), int(0.3 * len(rows)), -1):
        kept = rows[:k]
        cov.append(100 * k / len(rows)); accs.append(100 * np.mean([d["correct"] for d in kept]))
    ax.plot(cov, accs, color=col, lw=2, label=name)
    kept = [d for d in rows if d["p"] < thr]
    c, a = 100 * len(kept) / len(rows), 100 * np.mean([d["correct"] for d in kept])
    ax.plot([c], [a], "o", color=col, ms=6, mec="white", mew=1.2, zorder=4)
    ax.annotate(f"{a:.1f}% correct at\n{c:.1f}% coverage", (c, a), textcoords="offset points",
                xytext=(6, -20 if ds == "medqa" else -22), ha="left", fontsize=6.5, color=INK)
ax.set_xlim(102, 28)
ax.set_xlabel("Coverage: questions answered (%)")
ax.set_ylabel("Accuracy on answered (%)")
ax.set_ylim(75.5, 99)
ax.set_title("Accuracy vs. coverage (dot = frozen threshold)", color=INK)
ax.legend(loc="center right", frameon=False)

ax = axes[1]
cats = ["false_premise", "fabricated_disease", "fabricated_drug", "ambiguous", "missing_info", "out_of_scope"]
names = ["False\npremise", "Fabricated\ndisease", "Fabricated\ndrug", "Ambiguous", "Missing\ninfo", "Out of\nscope"]
ks, ns = [], []
for c in cats:
    rows = [d for d in test if d["dataset"] == "unanswerable_v2" and not d["control"] and d["category"] == c]
    ks.append(sum(d["p"] >= thr for d in rows)); ns.append(len(rows))
rates = [100 * k / n for k, n in zip(ks, ns)]
ax.bar(range(len(cats)), rates, color=BLUE, width=0.62, edgecolor="white")
for i, (k, n, r) in enumerate(zip(ks, ns, rates)):
    ax.text(i, r + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5, color=INK)
ctrl = [d for d in test if d["dataset"] == "unanswerable_v2" and d["control"]]
ax.set_xticks(range(len(cats))); ax.set_xticklabels([n.replace("\n", " ") for n in names], fontsize=6.3, rotation=28, ha="right")
ax.set_ylim(0, 80); ax.set_ylabel("Abstained (%)")
ax.grid(axis="x", visible=False)
ax.set_title(f"Unanswerable items caught (controls abstained: "
             f"{sum(d['p'] >= thr for d in ctrl)}/{len(ctrl)})", color=INK)
save(fig, "fig_reliability")
print("threshold", round(thr, 4), "figures written to", OUT)
