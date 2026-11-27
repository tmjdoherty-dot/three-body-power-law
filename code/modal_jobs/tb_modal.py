"""Three-body escape statistics vs force-law exponent n, on Modal.
Run from physics_threebody/:  python -m modal run modal_jobs/tb_modal.py --exp E1   (or E2, or small)

E1: equal masses, N cold starts per n (Agekyan-Anosova region), each run twice: unperturbed and x_C + 1e-7
    (sensitivity -> regular vs chaotic). t_max = 1000 t_cr.
E2: masses (1, 1, mu), mu in {0.25, 0.5, 2, 4}: who escapes, binary energies.
Exponents: plain integrator for n < 1 (rtol 1e-11), regularized w^p integrator for n = 2 - 2/p (rtol 1e-12).
Each finished chunk is appended to results/<exp>.jsonl immediately.
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

app = modal.App("threebody-forcelaw")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "numba==0.60.0")
         .env({"NUMBA_CACHE_DIR": "/tmp/numba", "OMP_NUM_THREADS": "1"})
         .add_local_python_source("tb_core", "tb_reg"))

PLAIN = {0.25: 2000, 0.5: 20000, 0.75: 20000}
REG_P = [2, 3, 4, 5, 6, 8, 10, 20]
CHUNK = 40


@app.function(image=image, cpu=1.0, memory=512, timeout=3600, retries=2)
def task(spec):
    import numpy as np
    from tb_core import run_one, aa_sample
    from tb_reg import run_reg
    exp, kind, val, masses, start, cnt, pert = spec[:7]
    tmax = spec[7] if len(spec) > 7 else 1000.0
    pts = aa_sample(np.random.default_rng(12345), start + cnt)[start:start + cnt]
    out = []
    t0 = time.time()
    for idx, (x, y) in enumerate(pts):
        rec = dict(exp=exp, kind=kind, val=val, m=masses, idx=start + idx, x=float(x), y=float(y))
        dl = 1e-7 if pert is True else (float(pert) if pert else 0.0)
        for tag, d in (("a", 0.0), ("b", dl)) if dl else (("a", 0.0),):
            t = time.time()
            if kind == "plain":
                r = run_one(x, y, masses, val, t_max_cr=tmax, rtol=1e-11, pert=d, max_steps=400_000_000)
            else:
                r = run_reg(x, y, masses, int(val), t_max_cr=tmax, rtol=1e-12, pert=d, max_steps=400_000_000)
            r["sec"] = time.time() - t
            rec[tag] = r
        out.append(rec)
    return dict(spec=list(spec), sec=time.time() - t0, res=out)


def specs(exp):
    S = []
    if exp == "E1":
        for n, N in PLAIN.items():
            S += [("E1", "plain", n, [1.0, 1.0, 1.0], s, min(CHUNK, N - s), True) for s in range(0, N, CHUNK)]
        for p in REG_P:
            S += [("E1", "reg", p, [1.0, 1.0, 1.0], s, CHUNK, True) for s in range(0, 20000, CHUNK)]
    elif exp == "E2":
        for mu in (0.25, 0.5, 2.0, 4.0):
            m = [1.0, 1.0, mu]
            for n in (0.5, 0.75):
                S += [("E2", "plain", n, m, s, CHUNK, False) for s in range(0, 4000, CHUNK)]
            for p in (2, 3, 4, 6, 10):
                S += [("E2", "reg", p, m, s, CHUNK, False) for s in range(0, 4000, CHUNK)]
    elif exp == "E3":   # long tails: t_max = 1e4 t_cr, fresh starts (seed offset 20000), no nudge
        for n in (0.5, 0.75):
            S += [("E3", "plain", n, [1.0, 1.0, 1.0], 20000 + s, 10, False, 10000.0) for s in range(0, 3000, 10)]
        for p in (2, 3):
            S += [("E3", "reg", p, [1.0, 1.0, 1.0], 20000 + s, 20, False, 10000.0) for s in range(0, 3000, 20)]
    elif exp == "E4":   # perturbation-size scan for the per-exchange amplification factor
        for dl in (1e-4, 1e-10):
            S += [("E4", "plain", 0.75, [1.0, 1.0, 1.0], s, 25, dl) for s in range(0, 5000, 25)]
            for p in (2, 3, 4, 6, 10, 20):
                S += [("E4", "reg", p, [1.0, 1.0, 1.0], s, 50, dl) for s in range(0, 5000, 50)]
    elif exp == "small":
        S = [("small", "reg", 3, [1.0, 1.0, 1.0], 0, 4, True), ("small", "plain", 0.75, [1.0, 1.0, 0.5], 0, 4, False)]
    # longest first so stragglers start early
    S.sort(key=lambda s: (s[1] != "plain", s[2] if s[1] == "plain" else 0))
    return S


@app.local_entrypoint()
def main(exp: str = "small"):
    S = specs(exp)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"{exp}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(tuple(json.dumps(json.loads(line)["spec"])))
                except Exception:
                    pass
    todo = [s for s in S if tuple(json.dumps(list(s))) not in done]
    print(f"{exp}: {len(S)} chunks, {len(S) - len(todo)} already done, launching {len(todo)}", flush=True)
    t0 = time.time()
    k = 0
    with open(path, "a") as f:
        for r in task.map(todo, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print("ERR", repr(r)[:300], flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            k += 1
            if k % 100 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} chunks, {time.time() - t0:.0f}s", flush=True)
