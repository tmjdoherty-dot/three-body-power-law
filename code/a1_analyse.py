"""A1: analyse E1 (equal masses) and E2 (unequal masses) against the written predictions T1-T3.
T1: P(tau > t) ~ t^{-2n/(n+2)}.  T2: f(|E_b|) ~ |E_b|^{-2/n} on |E_b| >= 1;  P(i escapes) ~ m_i^{-2/n}.
T3: regular fraction (same escaper and |dE_b/E_b| < 1e-3 under a 1e-7 nudge) vs n.
Usage: python a1_analyse.py   (reads results/E1.jsonl, results/E2.jsonl; works on partial files)"""
import json, os, sys
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    p = os.path.join(HERE, "results", name)
    recs = []
    if not os.path.exists(p):
        return recs
    with open(p) as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            recs += d["res"]
    return recs


def nval(r):
    return r["val"] if r["kind"] == "plain" else 2 - 2 / r["val"]


def tail_fit(tau, censored, lo, hi):
    """slope of log S(t) on [lo, hi] (S from all runs; censored runs count as > t up to t_max)."""
    ts = np.logspace(np.log10(lo), np.log10(hi), 12)
    S = np.array([(tau > t).mean() for t in ts])
    ok = S > 0
    if ok.sum() < 4:
        return np.nan, np.nan
    A = np.vstack([np.log(ts[ok]), np.ones(ok.sum())]).T
    coef, res, *_ = np.linalg.lstsq(A, np.log(S[ok]), rcond=None)
    # bootstrap error
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(200):
        tb = tau[rng.integers(0, len(tau), len(tau))]
        Sb = np.array([(tb > t).mean() for t in ts])
        okb = Sb > 0
        if okb.sum() >= 4:
            bs.append(np.polyfit(np.log(ts[okb]), np.log(Sb[okb]), 1)[0])
    return -coef[0], np.std(bs)


def mle_powerlaw(x, xmin, xmax):
    """MLE slope a of a truncated power law pdf ~ x^{-a} on [xmin, xmax] (grid search)."""
    x = x[(x >= xmin) & (x <= xmax)]
    if len(x) < 30:
        return np.nan, len(x)
    a_grid = np.linspace(0.2, 6, 2321)
    L = []
    lx = np.log(x).sum()
    for a in a_grid:
        if abs(a - 1) < 1e-9:
            Z = np.log(xmax / xmin)
        else:
            Z = (xmax ** (1 - a) - xmin ** (1 - a)) / (1 - a)
        L.append(-a * lx - len(x) * np.log(Z))
    return a_grid[int(np.argmax(L))], len(x)


def e1():
    R = load("E1.jsonl")
    if not R:
        print("no E1 yet")
        return
    by = defaultdict(list)
    for r in R:
        by[round(nval(r), 4)].append(r)
    print(f"E1: {len(R)} start pairs")
    print(" n     N    esc%   badE%  med_tau  T1 pred  fit[10,300]   fit[30,900]   reg%   |Eb| slope pred / MLE[1.2,50]  (N)")
    for n in sorted(by):
        rr = by[n]
        a = [r["a"] for r in rr]
        st = np.array([x["st"] for x in a])
        dE = np.array([x["dE"] for x in a])
        tau = np.array([x["tau"] for x in a])
        good = dE < 1e-5
        esc = (st == 0)
        pred = 2 * n / (n + 2)
        s1, e1_ = tail_fit(tau[good], ~esc[good], 10, 300)
        s2, e2_ = tail_fit(tau[good], ~esc[good], 30, 900)
        # regularity
        both = [(r["a"], r["b"]) for r in rr if r["a"]["st"] == 0 and r["b"]["st"] == 0
                and r["a"]["dE"] < 1e-5 and r["b"]["dE"] < 1e-5]
        reg = np.mean([(u["esc"] == v["esc"]) and abs(u["Eb"] - v["Eb"]) < 1e-3 * abs(u["Eb"]) for u, v in both]) \
            if both else np.nan
        Eb = -np.array([x["Eb"] for x in a])[esc & good]
        sl, nn = mle_powerlaw(Eb, 1.2, 50.0)
        print(f"{n:5.3f} {len(rr):6d} {100*esc.mean():6.1f} {100*(~good).mean():6.2f} {np.median(tau):8.1f} "
              f"{pred:7.3f}  {s1:6.3f}±{e1_:.3f}  {s2:6.3f}±{e2_:.3f}  {100*reg:5.1f}   {2/n:5.2f} / {sl:5.2f} ({nn})")


def e2():
    R = load("E2.jsonl")
    if not R:
        print("no E2 yet")
        return
    by = defaultdict(list)
    for r in R:
        by[(round(nval(r), 4), r["m"][2])].append(r["a"])
    print(f"\nE2: {len(R)} runs.  P(body of mass mu escapes): measured vs round-1 formula mu^(-2/n)/(2+mu^(-2/n)) [withdrawn mu_out factor; see a8_formulas.py]")
    print(" n     mu    N   esc%   P_meas        P_pred   |  fitted exponent from P ratio")
    for key in sorted(by):
        n, mu = key
        a = by[key]
        st = np.array([x["st"] for x in a])
        dE = np.array([x["dE"] for x in a])
        ok = (st == 0) & (dE < 1e-5)
        escs = np.array([x["esc"] for x in a])[ok]
        P = (escs == 2).mean()
        err = np.sqrt(P * (1 - P) / max(ok.sum(), 1))
        q = mu ** (-2 / n)
        Pp = q / (2 + q)
        # P3/P1 = (mu)^(-beta)  ->  beta = -ln(P3/P1)/ln(mu), P1 = (1-P)/2
        beta = -np.log(P / ((1 - P) / 2)) / np.log(mu) if 0 < P < 1 else np.nan
        print(f"{n:5.3f} {mu:5.2f} {len(a):5d} {100*ok.mean():5.1f}  {P:.4f}±{err:.4f}  {Pp:.4f}   |  beta = {beta:5.2f}  (pred 2/n = {2/n:4.2f})")


if __name__ == "__main__":
    e1()
    e2()
