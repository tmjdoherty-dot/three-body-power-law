"""Round 3 on Modal.  Run from physics_threebody/:  python -m modal run modal_jobs/tb_modal3.py --exp E8|E9|small
Every run now also records Imin (smallest moment of inertia about the CM, E = -1 units), the time of Imin, and a
histogram of closest-pair pericentres by l = |L|/L_max(E_pair) (bins <.01, <.03, <.1, <.3, <=1, unbound).
E8 (missing 1/|E_b| factor + chaos jump): equal masses, cold L = 0 starts, base + nudge 1e-8, t_max 1000;
    n = 3/4 (plain) and n = 1, 4/3, 3/2, 5/3, 1.8 (regularized), 8000 starts each; plus q = 0.01 at n = 1, 3/2 (base only).
E9 (matched ensembles): E = -1 and L/L0 = target exactly, L0 = L_max of the (m0, m1) pair at E;
    prep 'rot' (Agekyan-Anosova triangle + rigid rotation) vs 'sca' (binary 0-1 at separation 1, single at rest at 10);
    target 0.3, 0.7; masses (1,1,1), (1,1,1/2), (1,1,2); n = 1, 3/2; 6000 starts each; t_max 1000.
Each finished chunk is appended to results/<exp>.jsonl immediately; reruns skip finished chunks."""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

app = modal.App("threebody-forcelaw-3")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "numba==0.60.0")
         .env({"NUMBA_CACHE_DIR": "/tmp/numba", "OMP_NUM_THREADS": "1"})
         .add_local_python_source("tb_core", "tb_reg"))


@app.function(image=image, cpu=1.0, memory=512, timeout=3600, retries=2)
def task(spec):
    import numpy as np
    from tb_core import run_one, run_one_ic, aa_sample, rotating_matched, scatter_matched
    from tb_reg import run_reg, run_reg_ic
    out = []
    t0 = time.time()
    m = np.array(spec["m"], dtype=float)
    pts = aa_sample(np.random.default_rng(12345), spec["start"] + spec["cnt"])[spec["start"]:spec["start"] + spec["cnt"]]
    for idx, (x, y) in enumerate(pts):
        i = spec["start"] + idx
        rec = dict(idx=i)
        kw = dict(t_max_cr=spec["tmax"], rtol=spec["rtol"], max_steps=400_000_000)
        if spec.get("prep") in ("rot", "sca"):
            n = spec["val"] if spec["kind"] == "plain" else 2 - 2 / spec["val"]
            ic = rotating_matched(x, y, m, n, spec["target"]) if spec["prep"] == "rot" else \
                scatter_matched(i, m, n, spec["target"])
            if ic is None:
                rec["a"] = None
            else:
                X0, V0 = ic
                rec["a"] = run_one_ic(X0, V0, m, spec["val"], **kw) if spec["kind"] == "plain" else \
                    run_reg_ic(X0, V0, m, int(spec["val"]), **kw)
        else:
            for tag, d in [("a", 0.0)] + [(f"b{dl:g}", dl) for dl in spec["deltas"]]:
                if spec["kind"] == "plain":
                    rec[tag] = run_one(x, y, m, spec["val"], pert=d, q=spec["q"], **kw)
                else:
                    rec[tag] = run_reg(x, y, m, int(spec["val"]), pert=d, q=spec["q"], **kw)
        out.append(rec)
    return dict(spec=spec, sec=time.time() - t0, res=out)


def specs(exp):
    S = []
    if exp == "E8":
        base = dict(exp="E8", m=[1.0, 1.0, 1.0], deltas=[1e-8], tmax=1000.0, rtol=1e-12, q=0.0)
        S += [dict(base, kind="plain", val=0.75, rtol=1e-11, start=s, cnt=10) for s in range(0, 8000, 10)]
        for p in (2, 3, 4, 6, 10):
            S += [dict(base, kind="reg", val=p, start=s, cnt=40) for s in range(0, 8000, 40)]
        for p in (2, 4):
            S += [dict(base, kind="reg", val=p, q=0.01, deltas=[], start=s, cnt=50) for s in range(0, 8000, 50)]
    elif exp == "E9":
        for prep in ("rot", "sca"):
            for target in (0.3, 0.7):
                for mu in (1.0, 0.5, 2.0):
                    base = dict(exp="E9", prep=prep, target=target, m=[1.0, 1.0, mu], tmax=1000.0, rtol=1e-12,
                                kind="reg")
                    for p in (2, 4):
                        S += [dict(base, val=p, start=s, cnt=50) for s in range(0, 6000, 50)]
    elif exp == "E10":  # map the generalized 3D formula over spin and force law (rot), + sca checks at new n
        for p in (2, 3, 4, 6, 10):
            N = 10000 if p >= 6 else 6000
            for mu in (0.5, 2.0):
                for target in (0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
                    base = dict(exp="E10", prep="rot", target=target, m=[1.0, 1.0, mu], tmax=1000.0, rtol=1e-12,
                                kind="reg", val=p)
                    S += [dict(base, start=s, cnt=50) for s in range(0, N, 50)]
                if p in (3, 6, 10):
                    for target in (0.3, 0.7):
                        base = dict(exp="E10", prep="sca", target=target, m=[1.0, 1.0, mu], tmax=1000.0,
                                    rtol=1e-12, kind="reg", val=p)
                        S += [dict(base, start=s, cnt=50) for s in range(0, N, 50)]
    elif exp == "small":
        S = [dict(exp="small", m=[1.0, 1.0, 1.0], deltas=[1e-8], tmax=300.0, rtol=1e-12, q=0.0, kind="reg", val=4,
                  start=0, cnt=3),
             dict(exp="small", prep="sca", target=0.7, m=[1.0, 1.0, 2.0], tmax=300.0, rtol=1e-12, kind="reg", val=2,
                  start=0, cnt=3),
             dict(exp="small", prep="rot", target=0.3, m=[1.0, 1.0, 0.5], tmax=300.0, rtol=1e-12, kind="reg", val=4,
                  start=0, cnt=3)]
    S.sort(key=lambda s: (s["kind"] != "plain", 0))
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
