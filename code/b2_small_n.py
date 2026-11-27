"""B2: timing + energy check for the plain integrator at n = 0.25, 0.5, 0.75 with t_max = 1000 t_cr."""
import time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from tb_core import run_one, aa_sample
def job(a):
    n, s = a
    x, y = aa_sample(np.random.default_rng(s), 1)[0]
    t = time.time(); r = run_one(x, y, [1, 1, 1], n, t_max_cr=1000, rtol=1e-11); r['sec'] = time.time() - t; r['n'] = n
    return r
if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        R = list(ex.map(job, [(n, s) for n in (0.25, 0.5, 0.75) for s in range(8)]))
    for n in (0.25, 0.5, 0.75):
        rr = [r for r in R if r['n'] == n]
        print(n, 'sec', [round(r['sec'], 1) for r in rr], 'st', [r['st'] for r in rr], 'dE max %.1e' % max(r['dE'] for r in rr),
              'tau', [round(r['tau']) for r in rr])
