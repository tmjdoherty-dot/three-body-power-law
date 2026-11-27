"""A5: where does the extra ~|E_b|^-1 come from?  Joint distribution of the final binary (E_b, L_b) in E1 (L = 0).
Flux theory: at fixed E_b, L_b is distributed as the radial period T_r(E_b, L_b) on |L_b| <= L_max(E_b)
(uniform for n = 1).  Compare the measured distribution of l = |L_b| / L_max(E_b), and whether it narrows as |E_b| grows."""
import numpy as np
from collections import defaultdict
from a1_analyse import load, nval
R = load("E1.jsonl"); by = defaultdict(list)
for r in R:
    a = r["a"]
    if a["st"] == 0 and a["dE"] < 1e-5:
        by[round(nval(r), 4)].append((-a["Eb"], abs(a["Lb"])))
def Lmax(E, n, mu=0.5, k=1.0):
    # circular orbit at energy -E: r^-n = E/(k(1-n/2)), L^2 = mu n k r^(2-n)
    r = (E / (k * (1 - n / 2))) ** (-1 / n)
    return np.sqrt(mu * n * k * r ** (2 - n))
print("median l = |L_b|/L_max(E_b) by |E_b| bin (uniform-in-L flux theory at n=1 -> 0.5)")
bins = [1, 1.5, 2.5, 5, 10, 30]
print(" n      " + "  ".join(f"[{bins[i]},{bins[i+1]})" for i in range(len(bins)-1)) + "   P(l<0.1) overall")
for n in sorted(by):
    E, L = np.array(by[n]).T
    l = L / Lmax(E, n)
    cells = []
    for i in range(len(bins) - 1):
        m = (E >= bins[i]) & (E < bins[i + 1])
        cells.append(f"{np.median(l[m]):.3f}({m.sum():5d})" if m.sum() > 30 else "     -     ")
    print(f" {n:5.3f} " + " ".join(cells) + f"   {np.mean(l < 0.1):.3f}  max l {l.max():.3f}")
