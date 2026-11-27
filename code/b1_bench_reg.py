"""B1: regularized integrator: n=1 cross-check vs plain Jacobi integrator, then p = 3, 4, 6, 10."""
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tb_core import run_one, aa_sample
from tb_reg import run_reg


def job(args):
    p, rtol, kind = args
    pts = aa_sample(np.random.default_rng(1), 40)
    t = time.time()
    if kind == 'plain':
        R = [run_one(x, y, [1, 1, 1], 1.0, t_max_cr=300, rtol=rtol) for x, y in pts]
    else:
        R = [run_reg(x, y, [1, 1, 1], p, t_max_cr=300, rtol=rtol) for x, y in pts]
    return p, rtol, kind, (time.time() - t) / len(pts), R


if __name__ == "__main__":
    run_reg(0.2, 0.5, [1, 1, 1], 2, t_max_cr=5)
    run_one(0.2, 0.5, [1, 1, 1], 1.0, t_max_cr=5)
    jobs = [(2, 1e-12, 'plain'), (2, 1e-10, 'reg'), (2, 1e-12, 'reg')] + \
           [(p, r, 'reg') for p in (3, 4, 6, 10) for r in (1e-10, 1e-12)]
    with ProcessPoolExecutor(11) as ex:
        for p, rtol, kind, dt, R in ex.map(job, jobs):
            st = np.array([r['st'] for r in R]); dE = np.array([r['dE'] for r in R])
            tau = np.array([r['tau'] for r in R]); steps = np.array([r['steps'] for r in R])
            esc = np.array([r['esc'] for r in R])
            tm = np.median(tau[st == 0]) if (st == 0).any() else -1
            print(f"p={p} n={2-2/p:.3f} {kind} rtol={rtol:g}: {dt*1e3:.0f} ms/run, status {np.bincount(st, minlength=4)}, "
                  f"dE med {np.median(dE):.1e} max {dE.max():.1e}, tau med {tm:.1f}, steps med {np.median(steps):.0f} "
                  f"max {steps.max()}, esc[:16] {''.join(str(e) if e >= 0 else '-' for e in esc[:16])}", flush=True)
