"""A2: E2 escape probabilities split by lifetime (quick ejections vs long democratic interactions) and by number of
pair exchanges, against the round-1 formula P(mu) = mu^(-2/n) / (2 + mu^(-2/n)), which includes the withdrawn mu_out factor (see a8_formulas.py for the corrected comparison)."""
import numpy as np
from collections import defaultdict
from a1_analyse import load, nval
R = load("E2.jsonl")
by = defaultdict(list)
for r in R:
    by[(round(nval(r), 4), r["m"][2])].append(r["a"])
print(" n     mu  | P_pred | P(tau<3)  N    | P(3<tau<30) N   | P(tau>30)  N   | P(nrel>=20)  N")
for key in sorted(by):
    n, mu = key
    a = [x for x in by[key] if x["st"] == 0 and x["dE"] < 1e-5]
    tau = np.array([x["tau"] for x in a]); esc = np.array([x["esc"] for x in a]); nr = np.array([x["nrel"] for x in a])
    q = mu ** (-2 / n); Pp = q / (2 + q)
    cells = []
    for m in (tau < 3, (tau >= 3) & (tau < 30), tau >= 30, nr >= 20):
        cells.append(f"{(esc[m]==2).mean() if m.sum() else np.nan:.3f} {m.sum():5d}")
    print(f"{n:5.3f} {mu:4.2f} | {Pp:.3f}  | " + " | ".join(cells))
