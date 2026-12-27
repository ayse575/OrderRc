"""Experiment 6. Rebuild paired comparisons from saved runs without refitting."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from math import isfinite

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "experiment6"
SCENARIOS = ("Reference", "Moderate shocks", "Frequent shocks", "Larger weights")
EX, MS, SR = METHODS = ("Exact DP", "Multi-Start Swap", "SparseRC")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["scenario"] in SCENARIOS and r["method"] in METHODS:
                yield r


def key(r):
    return int(r["d"]), int(r["n"]), r["scenario"], int(r["seed"]), r["method"]


def collect():
    records = {}
    paths = [ROOT / "multistart/experiment1_exact20/runs.csv", ROOT / "experiment5/runs.csv"]
    paths.extend(sorted((ROOT / "experiment5_30/checkpoints").glob("*.csv")))
    for path in paths:
        for r in read(path):
            # State-limit checkpoints omit n in Experiment 5_30 (N = 500).
            if r.get("status") == "state_limit" and r["d"] == "30":
                r.setdefault("n", "500")
            k = key(r)
            if k[0] not in (6, 8, 10, 12, 20, 30):
                continue
            if k[0] == 30 and path in paths[:2]:
                continue
            if k in records:
                old = records[k]
                if path != paths[1] or "evaluation_loss" in old:
                    raise ValueError(f"Duplicate run {k}")
                for field in ("k","p","std","low","high","scale","uniform","shd","edges"):
                    if old[field] != r[field]:
                        raise ValueError(f"Conflicting {field} for {k}")
                r = {**old, **r}
            records[k] = r
    return records


def gap(value, optimum):
    if value is None or optimum is None or float(optimum) <= 0:
        return None
    g = 100 * (float(value) / float(optimum) - 1)
    if not isfinite(g) or g < -1e-5:
        raise ValueError(f"Check objective compatibility: {value} vs {optimum}")
    return max(0., g)


def build():
    records = collect()
    groups = defaultdict(list)
    runs = []
    for (d,n,label,seed,m), r in sorted(records.items()):
        peers = {a: records.get((d,n,label,seed,a), {}) for a in METHODS}
        for a, other in peers.items():
            for field in ("p","k","low","high","std","scale","uniform","omega"):
                if field in other and field in r and other[field] != r[field]:
                    raise ValueError(f"Different settings for {label}, {d}, {seed}, {field}")
        status = r.get("status","success")
        ok = status == "success"
        valid = int(r.get("dag_valid",1)) if ok else None
        opt = peers[EX].get("loss") if peers[EX].get("status","success") == "success" else None
        paired = all(a.get("status","success") == "success" and a.get("evaluation_loss")
                     and a.get("dag_valid") == "1" for a in peers.values())
        raw = gap(r.get("loss"),opt) if ok and valid and m != SR else None
        post = gap(r.get("evaluation_loss"),opt) if valid else None
        row = dict(d=d,n=n,scenario=label,seed=seed,method=m,status=status,
                   seconds=float(r["seconds"]) if r.get("seconds") else None,
                   states=r.get("states"),local_calls=r.get("local_calls"),
                   shd=float(r["shd"]) if ok else None,
                   normalized_shd=float(r["shd"])/(d*float(r["k"])) if ok else None,
                   dag_valid=valid,optimal_loss=opt,order_loss=r.get("loss") if m != SR else None,
                   evaluation_loss=r.get("evaluation_loss"),raw_gap_pct=raw,
                   post_gap_pct=post,paired_post_gap_pct=post if paired else None)
        runs.append(row)
        groups[d,n,label,m].append(row)
    summary = []
    for (d,n,label,m), rows in groups.items():
        good = [r for r in rows if r["status"]=="success"]
        record = dict(d=d,n=n,scenario=label,method=m,recorded=len(rows),completed=len(good),
                      valid=sum(r["dag_valid"] for r in good))
        for field in ("seconds","shd","normalized_shd","raw_gap_pct","paired_post_gap_pct"):
            vals = [r[field] for r in good if r[field] is not None]
            record[field+"_count"] = len(vals)
            record[field] = (median if field=="seconds" else mean)(vals) if vals else None
        summary.append(record)
    OUT.mkdir(exist_ok=True)
    for name, data in [("runs",runs),("summary",summary)]:
        with (OUT / (name+".csv")).open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return runs, summary


if __name__ == "__main__":
    runs, summary = build()
    print(len(runs), "records in", len(summary), "groups saved to", OUT)
