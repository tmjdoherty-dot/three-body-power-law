"""A6: round 2.
E5 (Bertrand-dip test): per-exchange amplification Lambda(n) from k*(delta), delta = 1e-6, 1e-8, 1e-10,
    with bootstrap errors (resampling start points). Prediction (precession shear): minimum at n = 1.
E6 (spinning starts, q = 0.1, 0.5) vs E2/E1 (q = 0): escape probabilities and the asymptotic |E_b| exponent
    (2/n from flux theory; 2/n + 1 measured at L = 0)."""
import json, os
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def chunks(name):
    with open(os.path.join(HERE, "results", name)) as f:
        for line in f:
            yield json.loads(line)


def nv(spec):
    return spec["val"] if spec["kind"] == "plain" else 2 - 2 / spec["val"]


def shear(n):
    return abs(2 * np.pi / (2 - n) - 2 * np.pi / np.sqrt(2 - n))


def kstar(k, g):
    best = (-np.inf, np.nan)
    for ks in np.linspace(0, 40, 801):
        for w in (0.5, 1, 1.5, 2, 3):
            p = np.clip(1 / (1 + np.exp(np.clip((k - ks) / w, -50, 50))), 1e-9, 1 - 1e-9)
            L = (g * np.log(p) + (1 - g) * np.log(1 - p)).sum()
            if L > best[0]:
                best = (L, ks)
    return best[1]


def e5():
    by = defaultdict(list)
    for d in chunks("E5.jsonl"):
        by[round(nv(d["spec"]), 4)] += d["res"]
    dls = [1e-6, 1e-8, 1e-10]
    print("E5: per-exchange amplification vs n (Bertrand-dip test).  shear = |2pi/(2-n) - 2pi/sqrt(2-n)|")
    print("  n     shear   N     k*(1e-6) k*(1e-8) k*(1e-10)   Lambda  [bootstrap 16-84%]")
    rng = np.random.default_rng(0)
    for n in sorted(by):
        rs = by[n]
        # per start: base nrel, and regular flag for each delta (None if a run failed)
        K, G = [], []
        for r in rs:
            a = r["a"]
            if a["st"] or a["dE"] >= 1e-5:
                continue
            row = []
            for dl in dls:
                b = r[f"b{dl:g}"]
                if b["st"] or b["dE"] >= 1e-5:
                    row.append(np.nan)
                else:
                    row.append(float((a["esc"] == b["esc"]) and abs(a["Eb"] - b["Eb"]) < 1e-3 * abs(a["Eb"])))
            K.append(a["nrel"])
            G.append(row)
        K = np.array(K, float)
        G = np.array(G)

        def lam(idx):
            ks = []
            for j in range(3):
                ok = np.isfinite(G[idx, j])
                ks.append(kstar(K[idx][ok], G[idx, j][ok]))
            ks = np.array(ks)
            sl = np.polyfit(np.log(dls), ks, 1)[0]
            return ks, (np.exp(-1 / sl) if sl < 0 else np.nan)
        allidx = np.arange(len(K))
        ks, L = lam(allidx)
        bs = [lam(rng.integers(0, len(K), len(K)))[1] for _ in range(40)]
        lo, hi = np.nanpercentile(bs, [16, 84])
        print(f"  {n:5.3f} {shear(n):5.2f} {len(K):5d}   {ks[0]:6.2f}   {ks[1]:6.2f}   {ks[2]:6.2f}     {L:5.2f}  [{lo:.2f}, {hi:.2f}]")


def e6():
    def slope_asym(E, lo=2.0, hi=50.0):
        x = E[(E >= lo) & (E <= hi)]
        if len(x) < 50:
            return np.nan, len(x)
        a_grid = np.linspace(0.5005, 7.0005, 1301)      # avoids a = 1 exactly (removable 0/0)
        lx = np.log(x).sum()
        L = np.array([-a * lx - len(x) * np.log((hi ** (1 - a) - lo ** (1 - a)) / (1 - a)) for a in a_grid])
        return a_grid[int(np.nanargmax(L))], len(x)

    cells = defaultdict(list)
    for d in chunks("E6.jsonl"):
        s = d["spec"]
        cells[(round(nv(s), 4), s["q"], s["m"][2])] += [r["a"] for r in d["res"]]
    for d in chunks("E1.jsonl"):
        s = d["spec"]
        n = s[2] if s[1] == "plain" else 2 - 2 / s[2]
        if d["res"][0]["idx"] < 4000:
            cells[(round(n, 4), 0.0, 1.0)] += [r["a"] for r in d["res"] if r["idx"] < 4000]
    for d in chunks("E2.jsonl"):
        s = d["spec"]
        n = s[2] if s[1] == "plain" else 2 - 2 / s[2]
        cells[(round(n, 4), 0.0, s[3][2])] += [r["a"] for r in d["res"]]
    ns = sorted({k[0] for k in cells if (k[0], 0.5, 1.0) in cells})
    print("\nE6: asymptotic |E_b| exponent (MLE on [3, 50], equal masses) vs spin q; flux 2/n, L=0 rule 2/n+1")
    print("  n     2/n   2/n+1 |  q=0          q=0.1        q=0.5        | median tau q=0/0.1/0.5 | esc% q=0.5")
    for n in ns:
        out = []
        taus = []
        for q in (0.0, 0.1, 0.5):
            a = [x for x in cells[(n, q, 1.0)] if x["dE"] < 1e-5]
            E = -np.array([x["Eb"] for x in a if x["st"] == 0])
            sl, N = slope_asym(E)
            out.append(f"{sl:5.2f} ({N:4d})")
            taus.append(np.median([x["tau"] for x in a]))
        esc = 100 * np.mean([x["st"] == 0 for x in cells[(n, 0.5, 1.0)]])
        print(f"  {n:5.3f} {2/n:5.2f} {2/n+1:5.2f} | " + "  ".join(out) + f" | {taus[0]:6.1f} {taus[1]:6.1f} {taus[2]:6.1f} | {esc:5.1f}")
    print("\nE6: P(body of mass mu escapes) vs spin; round-1 formula mu^(-2/n)/(2+mu^(-2/n)) [withdrawn mu_out factor; see a8_formulas.py]")
    print("  n     mu   pred   | q=0            q=0.1          q=0.5")
    for n in ns:
        for mu in (0.5, 2.0):
            q_ = mu ** (-2 / n)
            row = []
            for q in (0.0, 0.1, 0.5):
                a = [x for x in cells.get((n, q, mu), []) if x["st"] == 0 and x["dE"] < 1e-5]
                if not a:
                    row.append("      -      ")
                    continue
                P = np.mean([x["esc"] == 2 for x in a])
                row.append(f"{P:.3f}±{np.sqrt(P*(1-P)/len(a)):.3f}")
            print(f"  {n:5.3f} {mu:4.1f}  {q_/(2+q_):.3f}  | " + "  ".join(row))


if __name__ == "__main__":
    import sys
    if 'e6' not in sys.argv:
        e5()
    e6()
