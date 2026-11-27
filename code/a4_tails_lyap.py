"""A4: (E3) long-time lifetime tails to t = 1e4 t_cr for n = 1/2, 3/4, 1, 4/3 vs P(tau>t) ~ t^{-2n/(n+2)};
(E1+E4) per-exchange amplification factor Lambda(n) from how the 50%-regular exchange count k* moves with the
nudge size delta in {1e-4, 1e-7, 1e-10}:  k*(delta) = k0 - log(delta)/log(Lambda)."""
import numpy as np
from collections import defaultdict
from a1_analyse import load, nval

# ---------- E3 tails
R = load("E3.jsonl")
by = defaultdict(list)
for r in R:
    by[round(nval(r), 4)].append(r["a"])
pts = np.array([30, 100, 300, 1000, 3000, 9000])
print("E3: local cumulative slopes of S(t) between t =", pts.tolist())
for n in sorted(by):
    a = [x for x in by[n] if x["dE"] < 1e-5]
    tau = np.array([x["tau"] for x in a])
    S = np.array([(tau > t).mean() for t in pts])
    sl = [(-np.log(S[i + 1] / S[i]) / np.log(pts[i + 1] / pts[i])) if S[i + 1] > 0 else np.nan for i in range(len(pts) - 1)]
    # bootstrap error of the last two slopes
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(300):
        tb = tau[rng.integers(0, len(tau), len(tau))]
        Sb = np.array([(tb > t).mean() for t in pts[-3:]])
        bs.append([-np.log(Sb[i + 1] / Sb[i]) / np.log(pts[-3:][i + 1] / pts[-3:][i]) for i in range(2)])
    bs = np.std(np.array(bs), axis=0)
    bad = 100 * np.mean([x["dE"] >= 1e-5 for x in by[n]])
    cap = 100 * np.mean([x["st"] == 2 for x in by[n]])
    print(f"  n={n:5.3f} N={len(a)} pred {2*n/(n+2):.3f} | S(9000)={S[-1]:.4f} | slopes " +
          " ".join(f"{s:5.2f}" for s in sl) + f"  (last two ±{bs[0]:.2f}, ±{bs[1]:.2f}; badE {bad:.1f}%, step-cap {cap:.1f}%)")

# ---------- amplification per exchange
def reg_table(recs):
    out = defaultdict(list)
    for r in recs:
        u, v = r["a"], r.get("b")
        if v is None or u["st"] or v["st"] or u["dE"] >= 1e-5 or v["dE"] >= 1e-5:
            continue
        ok = (u["esc"] == v["esc"]) and abs(u["Eb"] - v["Eb"]) < 1e-3 * abs(u["Eb"])
        out[round(nval(r), 4)].append((u["nrel"], ok))
    return out


def kstar(rows):
    """logistic fit P(regular | k) = 1/(1+exp((k-k*)/w)) by maximum likelihood (grid)."""
    k = np.array([q[0] for q in rows], float)
    g = np.array([q[1] for q in rows], float)
    best = (-np.inf, None, None)
    for ks in np.linspace(0, 30, 601):
        for w in (0.5, 0.75, 1, 1.5, 2, 3, 4):
            p = 1 / (1 + np.exp(np.clip((k - ks) / w, -50, 50)))
            p = np.clip(p, 1e-9, 1 - 1e-9)
            L = (g * np.log(p) + (1 - g) * np.log(1 - p)).sum()
            if L > best[0]:
                best = (L, ks, w)
    return best[1], best[2]


E1 = [r for r in load("E1.jsonl") if r["idx"] < 5000]
E4 = load("E4.jsonl")
tabs = {1e-7: reg_table(E1)}
# E4 records do not store delta; recover it from each chunk's spec
import json, os
tabs[1e-4], tabs[1e-10] = defaultdict(list), defaultdict(list)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "E4.jsonl")) as f:
    for line in f:
        d = json.loads(line)
        dl = float(d["spec"][6])
        t = reg_table(d["res"])
        for n, rows in t.items():
            tabs[dl][n] += rows
print("\nPer-exchange amplification: k* (50% regular, logistic fit in number of pair exchanges) vs nudge size")
print("  n      k*(1e-4)  k*(1e-7)  k*(1e-10)   ln(Lambda) from 1e-7 vs 1e-10   Lambda   (1e-4 saturated, not used)")
for n in sorted(tabs[1e-7]):
    ks = []
    for dl in (1e-4, 1e-7, 1e-10):
        rows = tabs[dl].get(n, [])
        ks.append(kstar(rows)[0] if len(rows) > 200 else np.nan)
    ks = np.array(ks)
    x = np.log(np.array([1e-4, 1e-7, 1e-10]))
    ok = np.isfinite(ks) & (ks > 0.5)     # delta = 1e-4 is saturated (k* pinned at 0): excluded
    ok[0] = False
    if ok.sum() >= 2:
        slope = np.polyfit(x[ok], ks[ok], 1)[0]   # dk*/dln(delta) = -1/ln(Lambda)
        lnL = -1 / slope if slope < 0 else np.nan
    else:
        lnL = np.nan
    print(f"  {n:5.3f}   {ks[0]:7.2f}  {ks[1]:8.2f}  {ks[2]:8.2f}      {lnL:7.2f}            {np.exp(lnL):8.1f}")
