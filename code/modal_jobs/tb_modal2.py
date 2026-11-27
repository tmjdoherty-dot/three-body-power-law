"""Round 2 on Modal (general specs).  Run from physics_threebody/:  python -m modal run modal_jobs/tb_modal2.py --exp E5|E6|small
E5 (Bertrand-dip test): equal masses, cold starts, base run + nudges 1e-6, 1e-8, 1e-10 of x_C; t_max = 300 t_cr.
    n = 0.5, 0.6, 0.75, 0.9 (plain, rtol 1e-12) and n = 1, 4/3, 3/2 (regularized, rtol 1e-12). 8000 starts each.
E6 (spinning starts): rigid rotation with kinetic/|potential| = q in {0.1, 0.5}; masses (1,1,1), (1,1,0.5), (1,1,2);
    n = 0.5 (plain), 1, 4/3, 3/2, 5/3, 1.8 (regularized). 4000 starts each (same start points as E2), t_max = 1000.
Each finished chunk is appended to results/<exp>.jsonl immediately; reruns skip finished chunks."""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

app = modal.App("threebody-forcelaw-2")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "numba==0.60.0")
         .env({"NUMBA_CACHE_DIR": "/tmp/numba", "OMP_NUM_THREADS": "1"})
         .add_local_python_source("tb_core", "tb_reg"))


@app.function(image=image, cpu=1.0, memory=512, timeout=3600, retries=2)
def task(spec):
    import numpy as np
    from tb_core import run_one, aa_sample
    from tb_reg import run_reg
    pts = aa_sample(np.random.default_rng(12345), spec["start"] + spec["cnt"])[spec["start"]:spec["start"] + spec["cnt"]]
    out = []
    t0 = time.time()
    for idx, (x, y) in enumerate(pts):
        rec = dict(idx=spec["start"] + idx, x=float(x), y=float(y))
        for tag, d in [("a", 0.0)] + [(f"b{dl:g}", dl) for dl in spec["deltas"]]:
            kw = dict(t_max_cr=spec["tmax"], rtol=spec["rtol"], pert=d, q=spec["q"], max_steps=400_000_000)
            if spec["kind"] == "plain":
                r = run_one(x, y, spec["m"], spec["val"], **kw)
            else:
                r = run_reg(x, y, spec["m"], int(spec["val"]), **kw)
            rec[tag] = r
        out.append(rec)
    return dict(spec=spec, sec=time.time() - t0, res=out)


def specs(exp):
    S = []
    if exp == "E5":
        base = dict(exp="E5", m=[1.0, 1.0, 1.0], deltas=[1e-6, 1e-8, 1e-10], tmax=300.0, rtol=1e-12, q=0.0)
        for n in (0.5, 0.6, 0.75, 0.9):
            S += [dict(base, kind="plain", val=n, start=s, cnt=10) for s in range(0, 8000, 10)]
        for p in (2, 3, 4):
            S += [dict(base, kind="reg", val=p, start=s, cnt=40) for s in range(0, 8000, 40)]
    elif exp == "E6":
        for q in (0.1, 0.5):
            for mu in (1.0, 0.5, 2.0):
                base = dict(exp="E6", m=[1.0, 1.0, mu], deltas=[], tmax=1000.0, q=q)
                S += [dict(base, kind="plain", val=0.5, rtol=1e-11, start=s, cnt=10) for s in range(0, 4000, 10)]
                for p in (2, 3, 4, 6, 10):
                    S += [dict(base, kind="reg", val=p, rtol=1e-12, start=s, cnt=40) for s in range(0, 4000, 40)]
    elif exp == "E7":   # tiny spins: is the L = 0 binary-energy law a smooth limit?
        for q in (0.0, 0.001, 0.01):
            base = dict(exp="E7", m=[1.0, 1.0, 1.0], deltas=[], tmax=1000.0, q=q, rtol=1e-12, kind="reg")
            for p in (2, 4, 10):
                S += [dict(base, val=p, start=s, cnt=50) for s in range(0, 8000, 50)]
    elif exp == "small":
        S = [dict(exp="small", m=[1.0, 1.0, 1.0], deltas=[1e-8], tmax=300.0, rtol=1e-12, q=0.0, kind="plain", val=0.9,
                  start=0, cnt=3),
             dict(exp="small", m=[1.0, 1.0, 2.0], deltas=[], tmax=1000.0, rtol=1e-12, q=0.5, kind="reg", val=3,
                  start=0, cnt=3)]
    S.sort(key=lambda s: (s["kind"] != "plain", s["val"] if s["kind"] == "plain" else 0))
    return S


def key(s):
    return json.dumps(s, sort_keys=True)


@app.local_entrypoint()
def main(exp: str = "small"):
    S = specs(exp)
    path = os.path.join(HERE, "results", f"{exp}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(key(json.loads(line)["spec"]))
                except Exception:
                    pass
    todo = [s for s in S if key(s) not in done]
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
