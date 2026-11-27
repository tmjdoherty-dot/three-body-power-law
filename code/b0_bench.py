"""B0: benchmark, energy conservation and tolerance check of the Jacobi-coordinate integrator."""
import time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from tb_core import run_one, aa_sample

def job(args):
    n, rtol = args
    pts = aa_sample(np.random.default_rng(1), 40)
    t = time.time()
    R = [run_one(x, y, [1, 1, 1], n, t_max_cr=300, rtol=rtol) for x, y in pts]
    return n, rtol, (time.time() - t) / len(pts), R

if __name__ == "__main__":
    run_one(0.2, 0.5, [1, 1, 1], 1.0, t_max_cr=5)
    jobs = [(n, r) for n in (0.5, 1.0, 1.5, 1.9) for r in (1e-9, 1e-11)]
    with ProcessPoolExecutor(8) as ex:
        for n, rtol, dt, R in ex.map(job, jobs):
            st = np.array([r['st'] for r in R]); dE = np.array([r['dE'] for r in R]); tau = np.array([r['tau'] for r in R])
            steps = np.array([r['steps'] for r in R]); esc = np.array([r['esc'] for r in R])
            print(f"n={n} rtol={rtol:g}: {dt*1e3:.0f} ms/run, status {np.bincount(st, minlength=4)}, dE med {np.median(dE):.1e} "
                  f"max {dE.max():.1e}, tau med {np.median(tau[st==0]):.1f}, steps med {np.median(steps):.0f} max {steps.max()}, "
                  f"esc[:12] {''.join(str(e) if e>=0 else '-' for e in esc[:12])}", flush=True)
