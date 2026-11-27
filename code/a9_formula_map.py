"""A9: map of the generalized 3D emissivity-blind formula P_s ~ (mu_B (m_a m_b)^(2/n))^(3/2) over spin (L/L0) and
force law n, resonant runs only (>= K pair exchanges), E10 (rotating starts; scattering checks at n = 4/3, 5/3, 1.8)
plus E9 (n = 1, 3/2 at L/L0 = 0.3, 0.7, both preparations).  Masses (1, 1, mu); P = P(body of mass mu escapes)."""
import json, os, sys
import numpy as np
from collections import defaultdict
from a8_formulas import weights

HERE = os.path.dirname(os.path.abspath(__file__))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 30
cells = defaultdict(list)
miss = defaultdict(int)
for name in ("E9.jsonl", "E10.jsonl"):
    with open(os.path.join(HERE, "results", name)) as f:
        for line in f:
            d = json.loads(line); s = d["spec"]
            if s["m"][2] == 1.0:
                continue
            key = (round(2 - 2 / s["val"], 3), s["target"], s["m"][2], s["prep"])
            for r in d["res"]:
                a = r["a"]
                if a is None:
                    miss[key] += 1
                elif a["st"] == 0 and a["dE"] < 1e-5:
                    cells[key].append((a["esc"], a["nrel"]))

ns = sorted({k[0] for k in cells})
targets = sorted({k[1] for k in cells})
print(f"Resonant runs (>= {K} exchanges). Entry: measured P(mu escapes) / 3D prediction, z-score [N]; rotating starts")
for mu in (0.5, 2.0):
    print(f"\nmu = {mu}")
    print("  L/L0 " + "".join(f"{'n=' + format(n, '.3f'):>24s}" for n in ns))
    for t in targets:
        row = []
        for n in ns:
            v = [e for e, k in cells.get((n, t, mu, "rot"), []) if k >= K]
            if len(v) < 100:
                row.append(f"{'-':>24s}" if (n, t, mu, "rot") not in miss else f"{'unreachable/few':>24s}")
                continue
            P = np.mean(np.array(v) == 2)
            Pp = weights([1, 1, mu], n, "3d")[2]
            z = (P - Pp) / np.sqrt(Pp * (1 - Pp) / len(v))
            row.append(f"{P:6.3f}/{Pp:5.3f} {z:+5.1f} [{len(v):4d}]".rjust(24))
        print(f"  {t:4.1f} " + "".join(row))

print("\nchi2 (3D formula) per n and spin band, rotating starts:")
bands = [(0.0, 0.2), (0.25, 0.8), (0.9, 1.1), (1.4, 2.1)]
for n in ns:
    out = []
    for lo, hi in bands:
        c2, c = 0.0, 0
        for (n_, t, mu, prep), lst in cells.items():
            if n_ != n or prep != "rot" or not (lo <= t <= hi):
                continue
            v = [e for e, k in lst if k >= K]
            if len(v) < 100:
                continue
            P = np.mean(np.array(v) == 2); Pp = weights([1, 1, mu], n, "3d")[2]
            c2 += ((P - Pp) / np.sqrt(Pp * (1 - Pp) / len(v))) ** 2; c += 1
        out.append(f"L/L0 {lo:.1f}-{hi:.1f}: {c2:6.1f}/{c}")
    print(f"  n={n:.3f}  " + "   ".join(out))

print("\nPreparation check at the new n (resonant): rot vs sca")
for key in sorted(k for k in cells if k[3] == "sca"):
    n, t, mu, _ = key
    vr = [e for e, k in cells.get((n, t, mu, "rot"), []) if k >= K]
    vs = [e for e, k in cells[key] if k >= K]
    if len(vr) < 100 or len(vs) < 100:
        print(f"  n={n:.3f} L/L0={t} mu={mu}: too few ({len(vr)}, {len(vs)})")
        continue
    pr = np.mean(np.array(vr) == 2); ps = np.mean(np.array(vs) == 2)
    z = (pr - ps) / np.sqrt(pr * (1 - pr) / len(vr) + ps * (1 - ps) / len(vs))
    print(f"  n={n:.3f} L/L0={t} mu={mu}: rot {pr:.3f} [{len(vr)}]  sca {ps:.3f} [{len(vs)}]  z={z:+.1f}")
