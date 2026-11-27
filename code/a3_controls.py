"""A3: controls on E1.
(i)  local slope of the survival function S(t) = P(tau > t) in log bins (is the tail a clean power law?);
(ii) density of the escaper energy E_out near 0+: f ~ E_out^gamma  ->  corrected tail exponent (1+gamma) 2n/(n+2);
(iii) regular fraction conditioned on lifetime bins (does lifetime alone explain the n-trend?)."""
import numpy as np
from collections import defaultdict
from a1_analyse import load, nval

R = load("E1.jsonl")
by = defaultdict(list)
for r in R:
    by[round(nval(r), 4)].append(r)

edges = np.array([3, 10, 30, 100, 300, 900])
print("(i) local cumulative slope -dlnS/dlnt between t-points", edges.tolist())
for n in sorted(by):
    a = [r["a"] for r in by[n] if r["a"]["dE"] < 1e-5]
    tau = np.array([x["tau"] for x in a])
    S = np.array([(tau > t).mean() for t in edges])
    sl = [(-np.log(S[i + 1] / S[i]) / np.log(edges[i + 1] / edges[i])) if S[i + 1] > 0 else np.nan for i in range(len(edges) - 1)]
    print(f"  n={n:5.3f} pred {2*n/(n+2):.3f}  S(900)={S[-1]:.4f}  slopes " + " ".join(f"{s:5.2f}" for s in sl))

print("\n(ii) escaper energy E_out near 0: MLE power gamma of f(E_out) on [1e-3, 0.05] (truncated power law), "
      "and corrected tail exponent (1+gamma)*2n/(n+2)")
for n in sorted(by):
    a = [r["a"] for r in by[n] if r["a"]["st"] == 0 and r["a"]["dE"] < 1e-5]
    Eo = np.array([x["Eout"] for x in a])
    lo, hi = 1e-3, 0.05
    x = Eo[(Eo >= lo) & (Eo <= hi)]
    if len(x) < 30:
        print(f"  n={n:5.3f}: too few ({len(x)})")
        continue
    gs = np.linspace(-0.95, 3, 791)
    L = []
    for g in gs:
        Z = (hi ** (g + 1) - lo ** (g + 1)) / (g + 1)
        L.append(g * np.log(x).sum() - len(x) * np.log(Z))
    L = np.array(L)
    g = gs[np.argmax(L)]
    ci = gs[L > L.max() - 2]
    frac = [(Eo < c).mean() for c in (0.01, 0.03, 0.1)]
    print(f"  n={n:5.3f}: gamma={g:5.2f} [{ci.min():.2f},{ci.max():.2f}] (N={len(x)})  corrected {((1+g)*2*n/(n+2)):.3f}"
          f"  P(Eout<.01,.03,.1)={frac[0]:.4f},{frac[1]:.4f},{frac[2]:.4f}")

print("\n(iii) regular fraction by lifetime bin (tau of unperturbed run, t_cr)")
bins = [0, 3, 10, 30, 100, 1001]
print("  n      " + "  ".join(f"[{bins[i]},{bins[i+1]})" for i in range(len(bins) - 1)))
for n in sorted(by):
    rows = []
    for r in by[n]:
        u, v = r["a"], r["b"]
        if u["st"] == 0 and v["st"] == 0 and u["dE"] < 1e-5 and v["dE"] < 1e-5:
            rows.append((u["tau"], (u["esc"] == v["esc"]) and abs(u["Eb"] - v["Eb"]) < 1e-3 * abs(u["Eb"])))
    if not rows:
        continue
    t = np.array([q[0] for q in rows]); g = np.array([q[1] for q in rows])
    cells = []
    for i in range(len(bins) - 1):
        m = (t >= bins[i]) & (t < bins[i + 1])
        cells.append(f"{100*g[m].mean():5.1f}%({m.sum():5d})" if m.sum() >= 20 else "     -      ")
    print(f"  {n:5.3f} " + " ".join(cells))
