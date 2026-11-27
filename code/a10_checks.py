"""A10: checks quoted in the write-up that were first run inline.
(a) E1: local slopes of the |E_b| density (asymptotic exponent vs 2/n and 2/n + 1).
(b) E1: late-tail slope of S(t) on [300, 900] with bootstrap errors, n >= 3/2; pooled chi2 of all late slopes
    (E3 for n <= 4/3, E1 for n >= 3/2) against 2n/(n+2) and against 2/3.
(c) E7: |E_b| local slopes at tiny spin (q = 0, 0.001, 0.01)."""
import json, os
import numpy as np
from collections import defaultdict
from a1_analyse import load, nval

HERE = os.path.dirname(os.path.abspath(__file__))
ed = np.array([1.0, 1.1, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 200])


def local_slopes(E, ed, minc=15):
    h, _ = np.histogram(E, ed)
    f = h / np.diff(ed)
    c = np.sqrt(ed[1:] * ed[:-1])
    return [(-np.log(f[i + 1] / f[i]) / np.log(c[i + 1] / c[i])) if h[i] > 0 and h[i + 1] >= minc else np.nan
            for i in range(len(f) - 1)]


R = load("E1.jsonl")
by = defaultdict(list)
for r in R:
    by[round(nval(r), 4)].append(r["a"])
print("(a) E1 local slopes of f(|E_b|) at", np.round(np.sqrt(ed[1:-1] * ed[2:]), 2).tolist())
for n in sorted(by):
    E = -np.array([a["Eb"] for a in by[n] if a["st"] == 0 and a["dE"] < 1e-5])
    print(f"  n={n:5.3f} 2/n={2/n:4.2f} 2/n+1={2/n+1:4.2f} | " + " ".join(f"{s:5.2f}" for s in local_slopes(E, ed)))

print("\n(b) late tail slopes")
rng = np.random.default_rng(1)
late = {}
for n in sorted(by):
    if n < 1.4:
        continue
    tau = np.array([a["tau"] for a in by[n] if a["dE"] < 1e-5])
    f = lambda t: -np.log((t > 900).mean() / (t > 300).mean()) / np.log(3)
    bs = [f(tau[rng.integers(0, len(tau), len(tau))]) for _ in range(500)]
    late[n] = (f(tau), np.std(bs))
R3 = load("E3.jsonl")
b3 = defaultdict(list)
for r in R3:
    b3[round(nval(r), 4)].append(r["a"]["tau"])
for n in sorted(b3):
    tau = np.array(b3[n])
    f = lambda t: -np.log((t > 9000).mean() / (t > 3000).mean()) / np.log(3)
    bs = [f(tau[rng.integers(0, len(tau), len(tau))]) for _ in range(500)]
    late[n] = (f(tau), np.nanstd([b for b in bs if np.isfinite(b)]))
c_pred = c_23 = 0
for n in sorted(late):
    s, e = late[n]
    zp = (s - 2 * n / (n + 2)) / e
    z2 = (s - 2 / 3) / e
    c_pred += zp ** 2
    c_23 += z2 ** 2
    print(f"  n={n:5.3f} slope {s:.2f} ± {e:.2f}  pred {2*n/(n+2):.3f} (z {zp:+.1f})  vs 2/3 (z {z2:+.1f})")
print(f"  pooled chi2: predicted law {c_pred:.1f}, constant 2/3 {c_23:.1f}, for {len(late)} points")

print("\n(c) E7 tiny spin: local slopes of f(|E_b|)")
ed7 = np.array([1.0, 1.25, 1.6, 2.2, 3.2, 5, 8, 13, 22, 40, 80])
c7 = defaultdict(list)
with open(os.path.join(HERE, "results", "E7.jsonl")) as fh:
    for line in fh:
        d = json.loads(line)
        s = d["spec"]
        c7[(2 - 2 / s["val"], s["q"])] += [r["a"] for r in d["res"]]
print("  bin centres", np.round(np.sqrt(ed7[1:-1] * ed7[2:]), 1).tolist())
for (n, q) in sorted(c7):
    E = -np.array([x["Eb"] for x in c7[(n, q)] if x["st"] == 0 and x["dE"] < 1e-5])
    print(f"  n={n:5.3f} q={q:<6} 2/n+1={2/n+1:4.2f} P(|Eb|>5)={np.mean(E > 5):.3f} | " +
          " ".join(f"{s:5.2f}" for s in local_slopes(E, ed7, 10)[1:]))
