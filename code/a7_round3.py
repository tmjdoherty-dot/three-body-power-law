"""A7: round 3.
(1) missing 1/|E_b| factor: (i) does |E_b| track rho_min^-n (rho_min = sqrt(Imin))?  (ii) local slope of
    P(rho_min < rho) at small rho: prediction 2 (codimension-2 approach to total collapse in the 3D reduced space);
    the flux-theory spectrum would need 2 - n.  (iii) q = 0.01: Sundman floor on rho_min.
(3) chaos jump: share of near-head-on pericentres (l < 0.03, l < 0.1) per n, and within each n whether head-on
    pericentres predict loss of predictability beyond the exchange count (logistic regression).
(2) matched ensembles: rotating vs scattering preparations at identical (E, L/L0, masses)."""
import json, os
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def chunks(name):
    with open(os.path.join(HERE, "results", name)) as f:
        for line in f:
            yield json.loads(line)


def nv(s):
    return s["val"] if s["kind"] == "plain" else 2 - 2 / s["val"]


def ok(a):
    return a is not None and a["st"] == 0 and a["dE"] < 1e-5


E8 = defaultdict(list)
for d in chunks("E8.jsonl"):
    E8[(round(nv(d["spec"]), 4), d["spec"]["q"])] += d["res"]

print("(1)(i) |E_b| vs rho_min: Spearman rank correlation of |E_b| with rho_min^-n, and median |E_b| rho_min^n by |E_b| bin")
bins = [1, 1.5, 3, 6, 15, 100]
for (n, q) in sorted(E8):
    if q:
        continue
    a = [r["a"] for r in E8[(n, q)] if ok(r["a"])]
    Eb = -np.array([x["Eb"] for x in a]); rho = np.sqrt([x["Imin"] for x in a])
    from scipy.stats import spearmanr
    hard = Eb > 3
    c_all = spearmanr(Eb, rho ** -n).correlation
    c_hard = spearmanr(Eb[hard], rho[hard] ** -n).correlation if hard.sum() > 20 else np.nan
    prod = Eb * rho ** n
    cells = []
    for i in range(len(bins) - 1):
        m = (Eb >= bins[i]) & (Eb < bins[i + 1])
        cells.append(f"{np.median(prod[m]):6.2f}" if m.sum() > 20 else "   -  ")
    print(f"  n={n:5.3f}  rho_s(all)={c_all:5.2f}  rho_s(|Eb|>3)={c_hard:5.2f}   median |Eb| rho^n per bin: " + " ".join(cells))

print("\n(1)(ii) P(rho_min < rho): local log-slopes at small rho (pred 2; flux-equivalent 2 - n)")
for (n, q) in sorted(E8):
    a = [r["a"] for r in E8[(n, q)] if r["a"]["dE"] < 1e-5]
    rho = np.sqrt(np.array([x["Imin"] for x in a]))
    R = 3 ** (1 / n) * np.sqrt(2)            # rough system size in these units (equal masses, I ~ R^2 * 2)
    x = rho / np.median(rho)
    grid = np.array([0.02, 0.04, 0.08, 0.16, 0.32])
    P = np.array([(x < g).mean() for g in grid])
    sl = [np.log(P[i + 1] / P[i]) / np.log(2) if P[i] > 0 else np.nan for i in range(len(grid) - 1)]
    Nlow = [(x < g).sum() for g in grid]
    print(f"  n={n:5.3f} q={q:<5} 2-n={2-n:4.2f}  rho/median: P(<.02,.04,.08,.16,.32) counts {Nlow}  slopes " +
          " ".join(f"{s:5.2f}" for s in sl) + f"   min rho/median {x.min():.4f}")

print("\n(3) pericentre mix and chaos: share of pericentres with l<0.03 / l<0.1, and within-n logistic regression")
print("    regular ~ 1 + nrel + N(l<0.1)   (coefficients per unit; t-ratio)")
import numpy.linalg as la


def logit_fit(X, y, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ w, -30, 30); p = 1 / (1 + np.exp(-z))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]); g = X.T @ (y - p)
        w += la.solve(H + 1e-8 * np.eye(len(w)), g)
    z = np.clip(X @ w, -30, 30); p = 1 / (1 + np.exp(-z)); W = p * (1 - p) + 1e-9
    cov = la.inv(X.T @ (X * W[:, None]) + 1e-8 * np.eye(len(w)))
    return w, np.sqrt(np.diag(cov))


for (n, q) in sorted(E8):
    if q:
        continue
    rows = []
    tot = np.zeros(6)
    for r in E8[(n, q)]:
        a, b = r["a"], r.get("b1e-08")
        tot += np.array(a["peri"])
        if b is None or not ok(a) or not ok(b):
            continue
        reg = (a["esc"] == b["esc"]) and abs(a["Eb"] - b["Eb"]) < 1e-3 * abs(a["Eb"])
        hp = a["peri"]
        rows.append((reg, a["nrel"], hp[0] + hp[1] + hp[2], sum(hp[:5])))
    R_ = np.array(rows, float)
    y = R_[:, 0]
    X = np.column_stack([np.ones(len(R_)), R_[:, 1], R_[:, 2], R_[:, 3] - R_[:, 2]])
    w, se = logit_fit(X, y)
    bound = tot[:5].sum()
    print(f"  n={n:5.3f}  share l<.03 {tot[:2].sum()/bound:.4f}  l<.1 {tot[:3].sum()/bound:.4f}  peri/exchange "
          f"{bound/max(sum(r['a']['nrel'] for r in E8[(n, q)]),1):6.1f} | coef nrel {w[1]:+.3f} ({w[1]/se[1]:+.1f}),"
          f" head-on(l<.1) {w[2]:+.3f} ({w[2]/se[2]:+.1f}), other peri {w[3]:+.4f} ({w[3]/se[3]:+.1f})  N={len(R_)}")

print("\n(2) matched ensembles: rotating (rot) vs scattering (sca) at the same E = -1, L/L0, masses")
E9 = defaultdict(list)
for d in chunks("E9.jsonl"):
    s = d["spec"]
    E9[(round(nv(s), 4), s["target"], s["m"][2], s["prep"])] += [r["a"] for r in d["res"]]
from scipy.stats import ks_2samp
print("  n     L/L0  mu   | P(mu escapes) rot      sca      | median|Eb| rot  sca | KS p(|Eb|) | median tau rot sca | esc% rot sca")
for key in sorted({k[:3] for k in E9}):
    rr = [x for x in E9[key + ("rot",)] if ok(x)]
    ss = [x for x in E9[key + ("sca",)] if ok(x)]
    def P(v):
        p = np.mean([x["esc"] == 2 for x in v]); return p, np.sqrt(p * (1 - p) / len(v))
    pr, er = P(rr); ps, es = P(ss)
    Er = -np.array([x["Eb"] for x in rr]); Es = -np.array([x["Eb"] for x in ss])
    ks = ks_2samp(Er, Es).pvalue
    tr = np.median([x["tau"] for x in E9[key + ("rot",)] if x is not None])
    ts = np.median([x["tau"] for x in E9[key + ("sca",)] if x is not None])
    er_ = 100 * np.mean([x is not None and x["st"] == 0 for x in E9[key + ("rot",)]])
    es_ = 100 * np.mean([x is not None and x["st"] == 0 for x in E9[key + ("sca",)]])
    n, t, mu = key
    print(f"  {n:5.3f} {t:4.1f} {mu:4.1f} | {pr:.3f}±{er:.3f}  {ps:.3f}±{es:.3f} | {np.median(Er):6.3f} {np.median(Es):6.3f} | "
          f"{ks:9.2e} | {tr:7.1f} {ts:6.1f} | {er_:5.1f} {es_:5.1f}")
