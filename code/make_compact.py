"""Convert the raw per-chunk run files (results/E*.jsonl, ~600 MB in total) into one compact gzipped CSV per experiment (split by p if over 24 MB),
one row per integration. Usage: python make_compact.py [src_dir] [out_dir]   (defaults: results, ../data)
Columns: exp, kind (plain/reg), n, p (regularized only), m3 (third mass; m1 = m2 = 1), q (rotation), prep, target (L/L0),
idx (start index), run (a = base, b<delta> = nudged copy), delta, st (0 escaped, 1 t_max, 2 step cap, 3 underflow),
esc (escaper index), tend, tau (crossing times), Eout, Eb, Lb, nrel (pair exchanges), steps, dE, Imin, tImin,
peri0..peri5 (pericentre counts by l = |L|/L_max: <.01, <.03, <.1, <.3, <=1, unbound)."""
import csv, glob, gzip, json, os, sys

src = sys.argv[1] if len(sys.argv) > 1 else "results"
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("..", "data")
os.makedirs(out, exist_ok=True)
cols = ["exp", "kind", "n", "p", "m3", "q", "prep", "target", "idx", "run", "delta", "st", "esc", "tend", "tau", "Eout",
        "Eb", "Lb", "nrel", "steps", "dE", "Imin", "tImin"] + [f"peri{i}" for i in range(6)]


def g(x, d=8):
    return "" if x is None else (f"{x:.{d}g}" if isinstance(x, float) else x)


for path in sorted(glob.glob(os.path.join(src, "E*.jsonl"))):
    name = os.path.basename(path)[:-6]
    rows = 0
    with open(path) as f, gzip.open(os.path.join(out, f"{name}.csv.gz"), "wt", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(cols)
        for line in f:
            d = json.loads(line)
            s = d["spec"]
            if isinstance(s, list):          # round-1 format: (exp, kind, val, masses, start, cnt, pert[, tmax])
                spec = dict(exp=s[0], kind=s[1], val=s[2], m=s[3], q=0.0)
                b_delta = 1e-7 if s[6] is True else (float(s[6]) if s[6] else 0.0)
            else:
                spec = s
                b_delta = 1e-7
            kind, val = spec["kind"], spec["val"]
            n = val if kind == "plain" else 2 - 2 / val
            p = "" if kind == "plain" else int(val)
            for r in d["res"]:
                for tag, a in r.items():
                    if not (tag == "a" or tag.startswith("b")) or not isinstance(a, (dict, type(None))):
                        continue
                    if a is None:
                        continue
                    if tag == "a":
                        delta = 0.0
                    elif tag == "b":
                        delta = b_delta
                    else:
                        delta = float(tag[1:])
                    peri = a.get("peri", [""] * 6)
                    w.writerow([spec["exp"], kind, g(n), p, g(spec["m"][2]), g(spec.get("q", 0.0)), spec.get("prep", "cold"),
                                g(spec.get("target", "")), r["idx"], tag, g(delta), a["st"], a["esc"], g(a["tend"]),
                                g(a["tau"]), g(a["Eout"]), g(a["Eb"]), g(a["Lb"]), a["nrel"], a["steps"], g(a["dE"], 3),
                                g(a.get("Imin", "")), g(a.get("tImin", ""))] + list(peri))
                    rows += 1
    print(f"{name}: {rows} rows -> {os.path.getsize(os.path.join(out, name + '.csv.gz')) / 1e6:.1f} MB")

# Keep every file under GitHub's 25 MB upload limit: split any larger file by p (one part per force law),
# e.g. E10.csv.gz -> E10_p2.csv.gz ... E10_p10.csv.gz. The parts share one header and can be concatenated.
for path in sorted(glob.glob(os.path.join(out, "E*.csv.gz"))):
    if os.path.getsize(path) <= 24e6:
        continue
    base = path[:-7]
    parts = {}
    with gzip.open(path, "rt", newline="") as f:
        hdr = f.readline()
        for line in f:
            p = line.split(",")[3]
            if p not in parts:
                parts[p] = gzip.open(f"{base}_p{p}.csv.gz", "wt", newline="")
                parts[p].write(hdr)
            parts[p].write(line)
    for fo in parts.values():
        fo.close()
    os.remove(path)
    print(f"{os.path.basename(path)} split into {len(parts)} parts by p")
