"""Write PolicyDiff pair files (baseline vs each other policy), results.csv and a summary of every episode."""
import csv, json, sys, itertools, math
from pathlib import Path
import numpy as np
from policydiff.recorder import Run, FORMAT_VERSION
from policydiff.scan import first_divergence
HERE = Path(__file__).parent; ORDER = ["groot", "cosmos3", "molmoact2", "xvla", "smolvla"]
BASE = sys.argv[1] if len(sys.argv) > 1 else "groot"
rec = {}
for f in (HERE / "rec").glob("libero_10-*-*-*.npz"):
    _, t, k, key = f.stem.split("-"); rec[key, int(t), int(k)] = dict(np.load(f))
def run(r):
    x = Run(str(r["name"]), "Simulation")
    for i, a in enumerate(r["actions"]):
        e = r["eef"][i]
        x.log({"Hand x (m)": e[0], "Hand y (m)": e[1], "Hand z (m)": e[2], "Gripper opening (m)": e[7] - e[8]},
              {f"Action {j}": v for j, v in enumerate(a)}, float(r["reward"][i]))
    ok = r["success"].any(); n = len(r["actions"])
    return x, (f"Success at step {int(np.argmax(r['success'])) + 1}" if ok else f"No success in {n} steps")
def pair(a, b, t, k):
    (ra, oa), (rb, ob) = run(rec[a, t, k]), run(rec[b, t, k])
    return dict(format=FORMAT_VERSION, task=f"libero_10 {t}: {rec[a, t, k]['task']}", signals=ra.schema, seed=k, dt=.05, runs=[ra.data(oa), rb.data(ob)])
keys = [k for k in ORDER if any(q[0] == k for q in rec)]
eps = sorted({(t, k) for _, t, k in rec}); full = [e for e in eps if all((q, *e) in rec for q in keys)]
print("episodes per policy", {k: sum(q[0] == k for q in rec) for k in keys}, "shared", len(full))
if BASE not in keys or not full:
    sys.exit(f"Record {BASE} first, and at least one episode that every recorded policy shares")
start = max((np.abs(rec[a, *e]["qpos"][0] - rec[keys[0], *e]["qpos"][0]).max(), a, e) for a in keys for e in full)
if start[0] > 0:
    sys.exit(f"{start[1]} started episode {start[2]} from a different state")
def wilson(s, n, z=1.96):
    p = s / n; d = 1 + z*z/n; c = p + z*z/2/n; h = z*math.sqrt(p*(1-p)/n + z*z/4/n/n); return round((c-h)/d*100), round((c+h)/d*100)
summary = dict(keys=keys, episodes=[], policies={})
for k in keys:
    s = [bool(rec[k, *e]["success"].any()) for e in full]; T = [int(np.argmax(rec[k, *e]["success"])) + 1 for e in full if rec[k, *e]["success"].any()]
    path = [np.linalg.norm(np.diff(rec[k, *e]["eef"][:, :3], axis=0), axis=1).sum() for e in full if rec[k, *e]["success"].any()]
    summary["policies"][k] = dict(name=str(rec[k, *full[0]]["name"]), repo=str(rec[k, *full[0]]["repo"]), wins=sum(s), n=len(s), ci=wilson(sum(s), len(s)),
        median_s=float(np.median(T)) / 20 if T else None, path_m=float(np.median(path)) if path else None, wall_per_step=float(np.median([rec[k, *e]["wall"] / len(rec[k, *e]["actions"]) for e in full])))
    print(k, summary["policies"][k])
for t, k in full:
    row = dict(task=t, ep=k, text=str(rec[keys[0], t, k]["task"]), step={q: (int(np.argmax(rec[q, t, k]["success"])) + 1 if rec[q, t, k]["success"].any() else None) for q in keys})
    row["div"] = {}
    for q in keys:
        if q != BASE:
            d = first_divergence(pair(BASE, q, t, k)); row["div"][q] = d
    summary["episodes"].append(row); print(t, k, row["step"], {q: d and (d["signal"], d["seconds"]) for q, d in row["div"].items()})
for a, b in itertools.combinations(keys, 2):
    A = [e for e in full if rec[a, *e]["success"].any() and not rec[b, *e]["success"].any()]; B = [e for e in full if rec[b, *e]["success"].any() and not rec[a, *e]["success"].any()]
    n = len(A) + len(B); p = min(1, 2 * sum(math.comb(n, i) for i in range(min(len(A), len(B)) + 1)) / 2**n) if n else 1
    print(f"{a} only {len(A)}  {b} only {len(B)}  McNemar p={p:.3f}"); summary.setdefault("pairs", []).append(dict(a=a, b=b, a_only=len(A), b_only=len(B), p=p))
out = HERE / "pairs"; out.mkdir(exist_ok=True)
for q in keys:
    if q != BASE: (out / f"{BASE}-vs-{q}.json").write_text(json.dumps([pair(BASE, q, *e) for e in full]))
(HERE / "summary.json").write_text(json.dumps(summary, indent=1))
with open(HERE / "results.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["task", "start", "policy", "success", "success_step", f"split_from_{BASE}_s", "split_signal"])
    for e in summary["episodes"]:
        for q in keys:
            d = e["div"].get(q) or {}; w.writerow([e["task"], e["ep"], summary["policies"][q]["name"], e["step"][q] is not None, e["step"][q] or "", d.get("seconds", ""), d.get("signal", "")])
