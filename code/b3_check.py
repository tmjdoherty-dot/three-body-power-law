"""B3: (a) reproduce an E1 result with the new code (q = 0) bit-for-bit; (b) L/L0 of rotating starts;
(c) plain integrator energy check at n = 1.1, 1.2 (needed for the Bertrand-dip test)."""
import json, numpy as np
from concurrent.futures import ProcessPoolExecutor
from tb_core import run_one, aa_sample, cold_start
from tb_reg import run_reg
def job(n):
    pts = aa_sample(np.random.default_rng(7), 40)
    R = [run_one(x, y, [1, 1, 1], n, t_max_cr=300, rtol=1e-11) for x, y in pts]
    dE = np.array([r['dE'] for r in R]); st = np.array([r['st'] for r in R])
    return n, np.median(dE), (dE > 1e-5).mean(), np.bincount(st, minlength=4)
if __name__ == "__main__":
    d = json.loads(open("results/E1.jsonl").readline())
    r0 = d["res"][0]; kind, val = d["spec"][1], d["spec"][2]
    f = run_one if kind == "plain" else run_reg
    rr = f(r0["x"], r0["y"], [1.0, 1.0, 1.0], val if kind == "plain" else int(val), t_max_cr=1000.0,
           rtol=1e-11 if kind == "plain" else 1e-12)
    print("reproduce E1 record:", kind, val, "old tau", r0["a"]["tau"], "new tau", rr["tau"], "old Eb", r0["a"]["Eb"], "new", rr["Eb"])
    # L/L0 for rotating starts: L0 = L_max of an equal-mass pair (mu=1/2, k=1) at E = -1
    pts = aa_sample(np.random.default_rng(3), 2000)
    m = np.ones(3)
    for n in (0.5, 1.0, 1.5, 1.8):
        r = (1 / (1 - n / 2)) ** (-1 / n); L0 = np.sqrt(0.5 * n * r ** (2 - n))
        for q in (0.1, 0.25, 0.5):
            Ls = []
            for x, y in pts:
                X, V, _ = cold_start(x, y, m, n, q)
                Ls.append(np.sum(m * (X[:, 0] * V[:, 1] - X[:, 1] * V[:, 0])))
            Ls = np.array(Ls) / L0
            print(f"n={n} q={q}: L/L0 median {np.median(Ls):.2f}, 10-90% [{np.percentile(Ls,10):.2f}, {np.percentile(Ls,90):.2f}]")
    with ProcessPoolExecutor(4) as ex:
        for n, med, bad, st in ex.map(job, [1.0, 1.1, 1.2, 1.25]):
            print(f"plain n={n}: dE median {med:.1e}, frac dE>1e-5 {bad:.3f}, status {st}")
