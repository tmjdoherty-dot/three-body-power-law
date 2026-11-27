"""A8: escape probabilities of RESONANT encounters (>= K pair exchanges) in every unequal-mass dataset (E2: L = 0;
E6: rotating q = 0.1, 0.5; E9: matched L/L0 = 0.3, 0.7, both preparations), against three emissivity-blind formulas
generalized to V = -m m / r^n. With binary B = (a, b) left behind by escaper s, L0_B^2 ~ mu_B k_B^(2/n), k_B = m_a m_b:
  '2d'      : P_s ~ mu_B k_B^(2/n)                   (arXiv:2608.30414 Eq. 16 for n = 1)
  '3d'      : P_s ~ (mu_B k_B^(2/n))^(3/2)            (Eq. 17 for n = 1)
  '2d*mu_s' : P_s ~ mu_s mu_B k_B^(2/n)              (round-1 variant, not derived)."""
import json, os
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def weights(m, n, form):
    m = np.asarray(m, float)
    M = m.sum()
    w = []
    for s in range(3):
        a, b = [i for i in range(3) if i != s]
        muB = m[a] * m[b] / (m[a] + m[b])
        base = muB * (m[a] * m[b]) ** (2 / n)
        if form == "2d":
            w.append(base)
        elif form == "3d":
            w.append(base ** 1.5)
        else:
            w.append(base * m[s] * (m[a] + m[b]) / M)
    w = np.array(w)
    return w / w.sum()


def nv(kind, val):
    return val if kind == "plain" else 2 - 2 / val


def main():
    cells = defaultdict(list)   # (dataset, n, Lspec, mu) -> list of (esc, nrel)
    with open(os.path.join(HERE, "results", "E2.jsonl")) as f:
        for line in f:
            d = json.loads(line); s = d["spec"]
            for r in d["res"]:
                a = r["a"]
                if a["st"] == 0 and a["dE"] < 1e-5:
                    cells[("E2 L=0", round(nv(s[1], s[2]), 3), "L=0", s[3][2])].append((a["esc"], a["nrel"]))
    for name, tag in (("E6.jsonl", "E6 rot"), ("E9.jsonl", None)):
        with open(os.path.join(HERE, "results", name)) as f:
            for line in f:
                d = json.loads(line); s = d["spec"]
                if s["m"][2] == 1.0:
                    continue
                L = f"q={s['q']}" if tag else f"L/L0={s['target']}"
                ds = tag if tag else f"E9 {s['prep']}"
                for r in d["res"]:
                    a = r["a"]
                    if a is not None and a["st"] == 0 and a["dE"] < 1e-5:
                        cells[(ds, round(nv(s["kind"], s["val"]), 3), L, s["m"][2])].append((a["esc"], a["nrel"]))

    for K in (30,):
        print(f"Resonant runs only (>= {K} pair exchanges). P(body of mass mu escapes), measured vs formulas; z-scores")
        print(f"{'dataset':10s} {'n':>5s} {'L':>9s} {'mu':>4s} {'N':>5s}  {'meas':>6s}   {'2d':>6s} {'z':>6s}   {'3d':>6s} {'z':>6s}   {'2d*mu_s':>7s} {'z':>6s}")
        chi = defaultdict(float)
        cnt = 0
        byL = defaultdict(lambda: defaultdict(float))
        for key in sorted(cells):
            ds, n, L, mu = key
            v = [e for e, k in cells[key] if k >= K]
            if len(v) < 150:
                continue
            P = np.mean(np.array(v) == 2)
            out = []
            for form in ("2d", "3d", "mu"):
                Pp = weights([1, 1, mu], n, form)[2]
                se = np.sqrt(Pp * (1 - Pp) / len(v))
                z = (P - Pp) / se
                chi[form] += z * z
                byL[ds.split()[0] + " " + L][form] += z * z
                out.append(f"{Pp:6.3f} {z:+6.1f}")
            byL[ds.split()[0] + " " + L]["N"] += 1
            cnt += 1
            print(f"{ds:10s} {n:5.3f} {L:>9s} {mu:4.2f} {len(v):5d}  {P:6.3f}   " + "   ".join(out))
        print(f"\nchi2 over {cnt} cells:  2d {chi['2d']:.0f}   3d {chi['3d']:.0f}   2d*mu_s {chi['mu']:.0f}")
        print("chi2 per spin class (cells):")
        for k in sorted(byL):
            print(f"  {k:14s} ({int(byL[k]['N'])} cells): 2d {byL[k]['2d']:7.0f}   3d {byL[k]['3d']:7.0f}   2d*mu_s {byL[k]['mu']:7.0f}")


if __name__ == "__main__":
    main()
