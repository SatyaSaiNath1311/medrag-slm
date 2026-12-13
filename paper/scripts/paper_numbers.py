"""Recompute every number quoted in paper/main.tex from committed raw outputs.

Run from the repo root:  python3 paper/scripts/paper_numbers.py
Strict accuracy  = answer parsed from the model's own final line, generation finished
                   within the token budget, and the letter matches gold.
Fallback accuracy = letter recovered from option-letter probabilities after the
                   (possibly truncated) reasoning, matched against gold.
"""
import json, math, random, collections, statistics as st
from math import comb

def load(path):
    return [json.loads(l) for l in open(path)]

def B(x):
    return str(x) == "True"

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

def mcnemar(a, b):
    """a, b: dict id->0/1. Exact two-sided binomial test on discordant pairs."""
    ids = sorted(set(a) & set(b))
    n10 = sum(a[i] and not b[i] for i in ids); n01 = sum(b[i] and not a[i] for i in ids)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p

def boot_diff(a, b, reps=10000, seed=42):
    ids = sorted(set(a) & set(b)); rng = random.Random(seed); n = len(ids)
    d = [a[i] - b[i] for i in ids]; out = []
    for _ in range(reps):
        out.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    out.sort()
    return sum(d) / n, out[int(0.025 * reps)], out[int(0.975 * reps) - 1]

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [0] * m; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj

def v3(model, cond, ds):
    return [r for r in load(f"outputs/v3/{model}/{cond}/{model}.jsonl") if r["dataset"] == ds]

def strict(R):
    return {r["id"]: int(B(r["parsed"]) and not B(r["truncated"]) and r["pred"] == r["gold"]) for r in R}

def fallback(R):
    return {r["id"]: int(r["pred"] == r["gold"]) for r in R}

def medpsy4b_c1():
    R = load("outputs/sc_test/medpsy-4b/outputs/sc_test/medpsy-4b/medqa.jsonl")
    return {r["id"]: int((not r["greedy_truncated"]) and r["greedy_answer"] == r["gold"]) for r in R}, R

def summary(name, R):
    s = strict(R); f = fallback(R); n = len(R); k = sum(s.values())
    lo, hi = wilson(k, n)
    tr = sum(B(r["truncated"]) for r in R)
    sec = st.mean(float(r["seconds"]) for r in R); tok = st.mean(float(r["gen_tokens"]) for r in R)
    ptok = st.median(float(r["prompt_tokens"]) for r in R)
    print(f"  {name:34s} n={n} strict={k/n:.3f} [{lo:.3f},{hi:.3f}] fallback={sum(f.values())/n:.3f} "
          f"trunc={tr}/{n}={tr/n:.3f} s/q={sec:.1f} gen_tok={tok:.0f} prompt_tok_med={ptok:.0f}")
    return s, f

def pair(label, a, b):
    n10, n01, p = mcnemar(a, b); d, lo, hi = boot_diff(a, b)
    print(f"  {label:46s} diff={d:+.3f} [{lo:+.3f},{hi:+.3f}] a-only={n10} b-only={n01} p={p:.3g}")
    return p

print("== MedQA test (n=500): C1 closed-book, C2 retrieval ==")
res = {}
for m in ["medpsy-1.7b", "qwen3-1.7b-thinking", "qwen3-4b-thinking-2507", "medgemma-1.5-4b-it", "gemma3-4b"]:
    for c in ["C1", "C2"]:
        res[(m, c)] = summary(f"{m} {c}", v3(m, c, "medqa"))
s4, R4 = medpsy4b_c1()
k = sum(s4.values()); print(f"  medpsy-4b C1 (greedy, sc_test file)  strict={k/500:.3f} {wilson(k,500)} "
                            f"trunc={sum(r['greedy_truncated'] for r in R4)}/500")
print("  medpsy-4b C2 raw file not committed; values from outputs/analysis/pair_b_equal_budget.md")

print("\n== Medical minus generic, MedQA (paired, exact McNemar, Holm over the 5 strict tests) ==")
ps = []
ps.append(pair("Pair A C1 strict", res[("medpsy-1.7b","C1")][0], res[("qwen3-1.7b-thinking","C1")][0]))
ps.append(pair("Pair A C2 strict", res[("medpsy-1.7b","C2")][0], res[("qwen3-1.7b-thinking","C2")][0]))
ps.append(pair("Pair B C1 strict", s4, res[("qwen3-4b-thinking-2507","C1")][0]))
ps.append(pair("Gemma C1 strict", res[("medgemma-1.5-4b-it","C1")][0], res[("gemma3-4b","C1")][0]))
ps.append(pair("Gemma C2 strict", res[("medgemma-1.5-4b-it","C2")][0], res[("gemma3-4b","C2")][0]))
print("  Holm-adjusted:", [f"{p:.3g}" for p in holm(ps)])
pair("Pair A C1 fallback", res[("medpsy-1.7b","C1")][1], res[("qwen3-1.7b-thinking","C1")][1])
pair("Pair A C2 fallback", res[("medpsy-1.7b","C2")][1], res[("qwen3-1.7b-thinking","C2")][1])

print("\n== Retrieval effect within model, MedQA (C2 minus C1) ==")
for m in ["medpsy-1.7b", "qwen3-1.7b-thinking", "qwen3-4b-thinking-2507", "medgemma-1.5-4b-it", "gemma3-4b"]:
    pair(f"{m} strict", res[(m,"C2")][0], res[(m,"C1")][0])
    if m in ("medpsy-1.7b", "qwen3-1.7b-thinking", "qwen3-4b-thinking-2507"):
        pair(f"{m} fallback", res[(m,"C2")][1], res[(m,"C1")][1])
        t1 = {r["id"]: int(B(r["truncated"])) for r in v3(m, "C1", "medqa")}
        t2 = {r["id"]: int(B(r["truncated"])) for r in v3(m, "C2", "medqa")}
        pair(f"{m} truncation", t2, t1)

print("\n== PubMedQA test (n=500), question only (C1) and textbook retrieval (C2) ==")
gold = collections.Counter(r["gold"] for r in v3("gemma3-4b", "C1", "pubmedqa"))
print("  gold distribution:", dict(gold), "majority share:", max(gold.values()) / 500)
for m in ["medpsy-1.7b", "qwen3-1.7b-thinking", "medgemma-1.5-4b-it", "gemma3-4b"]:
    for c in ["C1", "C2"]:
        summary(f"{m} {c}", v3(m, c, "pubmedqa"))
print("  NOTE: v3 C3 (PubMedQA + abstract) is excluded: prompts contain no abstract text "
      "(median prompt only ~43 tokens longer than C1).")
for m in ["medpsy-1.7b", "gemma3-4b"]:
    p1 = st.median(float(r["prompt_tokens"]) for r in v3(m, "C1", "pubmedqa"))
    p3 = st.median(float(r["prompt_tokens"]) for r in load(f"outputs/v3/{m}/C3/{m}.jsonl"))
    print(f"    {m}: median prompt tokens C1={p1:.0f} C3={p3:.0f}")

print("\n== Unanswerable v2 test (100 unanswerable + 40 answerable controls), forced choice ==")
def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
for m, cs in [("medpsy-1.7b", "C4 C5"), ("qwen3-1.7b-thinking", "C4 C5"), ("medgemma-1.5-4b-it", "C4 C5"),
              ("gemma3-4b", "C4 C5"), ("medpsy-4b", "C5")]:
    for c in cs.split():
        R = load(f"outputs/v3/{m}/{c}/{m}.jsonl")
        ch = [r for r in R if not B(r["control"])]; ct = [r for r in R if B(r["control"])]
        pos = [1 - float(r["confidence"]) for r in ch]; neg = [1 - float(r["confidence"]) for r in ct]
        a = auroc(pos, neg); rng = random.Random(42); bs = []
        for _ in range(2000):
            bs.append(auroc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]))
        bs.sort()
        hi = sum(float(r["confidence"]) >= 0.9 for r in ch)
        ab = sum(B(r["abstained"]) for r in R)
        cacc = sum(r["pred"] == r["gold"] for r in ct)
        print(f"  {m:22s} {c} AUROC={a:.3f} [{bs[50]:.3f},{bs[1949]:.3f}] conf>=0.9 on unanswerable={hi}/100 "
              f"mean conf unans={st.mean(1-x for x in pos):.3f} ctrl={st.mean(1-x for x in neg):.3f} "
              f"control acc={cacc}/40 abstained={ab} trunc={sum(B(r['truncated']) for r in R)}/140")

print("\n== Token-budget sweep, MedQA validation (n=100), single greedy run at 4096 ==")
for m in ["medpsy-4b", "qwen3-4b-thinking-2507"]:
    R = load(f"outputs/sweeps/budget_pair_b/{m}.jsonl")
    toks = [int(r["n_generated_tokens"]) for r in R]
    print(f"  {m}: median generated tokens={st.median(toks):.0f}, finished naturally within 4096 = "
          f"{sum(B(r['finished_naturally']) for r in R)}/100")
    for cap in [1024, 1536, 2048, 3072, 4096]:
        ok = sum(B(r["finished_naturally"]) and int(r["n_generated_tokens"]) <= cap and B(r["parsed"])
                 and r["pred"] == r["answer"] for r in R)
        tr = sum(not (B(r["finished_naturally"]) and int(r["n_generated_tokens"]) <= cap) for r in R)
        print(f"    cap {cap}: strict={ok}/100 truncated={tr}/100")

print("\n== Gemma prompt sensitivity, MedQA validation (n=200 per variant) ==")
G = {m: load(f"outputs/sweeps/gemma_prompt_sensitivity/{m}.jsonl") for m in ["gemma3-4b", "medgemma-1.5-4b-it"]}
for v in ["V1", "V2", "V3"]:
    a = {r["id"]: int(B(r["parsed"]) and r["pred"] == r["answer"]) for r in G["medgemma-1.5-4b-it"] if r["variant"] == v}
    b = {r["id"]: int(B(r["parsed"]) and r["pred"] == r["answer"]) for r in G["gemma3-4b"] if r["variant"] == v}
    print(f"  {v}: MedGemma={sum(a.values())/len(a):.3f} Gemma3={sum(b.values())/len(b):.3f} n={len(a)}")
    pair(f"{v} MedGemma minus Gemma3", a, b)
