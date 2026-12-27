from data import *
import json, collections

def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def aggregate(rows):
    e=np.array([float(r["error"]) for r in rows])
    return dict(
        n=len(rows),
        rmse=float(np.sqrt(np.mean(e**2))),
        bias=float(np.mean(e)),
        mae=float(np.mean(np.abs(e))),
        reject=float(np.mean([int(r["reject"]) for r in rows])),
        positive=float(np.mean([int(r["positive"]) for r in rows])),
        coverage=float(np.mean([int(r["covered"]) for r in rows])),
        weight=float(np.mean([float(r["weight"]) for r in rows])),
        controls=float(np.mean([float(r["controls"]) for r in rows])),
        fallback=float(np.mean([int(r["fallback"]) for r in rows]))
    )

def main():
    rows=read_csv(ROOT/"results"/"trials.csv")
    groups=collections.defaultdict(list)
    for r in rows:
        for ds in (r["dataset"],"all"):
            for sc in (r["scenario"],"all"):
                groups[(ds,sc,r["effect"],r["method"])].append(r)
    summary=[]
    for (ds,sc,ef,me),v in groups.items():
        summary.append(dict(dataset=ds,scenario=sc,effect=ef,method=me,**aggregate(v)))
    with open(ROOT/"results"/"summary.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)

    models=read_csv(ROOT/"results"/"models.csv")
    mg=collections.defaultdict(list)
    for r in models:
        mg[(r["dataset"],r["familial"],r["model"])].append(r)
    ms=[]
    for (ds,fa,me),v in mg.items():
        ms.append(dict(dataset=ds,familial=int(fa),model=me,
            rmse=float(np.mean([float(r["rmse"]) for r in v])),
            rmse_sd=float(np.std([float(r["rmse"]) for r in v],ddof=1)),
            bias=float(np.mean([float(r["bias"]) for r in v])),
            wasserstein=float(np.mean([float(r["wasserstein"]) for r in v])) if v[0]["wasserstein"] else None,
            train_seconds=float(np.mean([float(r["train_seconds"]) for r in v])) if v[0]["train_seconds"] else None))
    with open(ROOT/"results"/"model_summary.json","w") as f:
        json.dump(ms,f,indent=2)

    # Paired bootstrap over independent training seeds, retaining all trials per seed.
    rng=np.random.default_rng(2026)
    comparisons=[]
    null=[r for r in rows if r["effect"]=="null"]
    key=lambda r:(r["dataset"],r["seed"],r["scenario"],r["rep"])
    proposed={key(r):float(r["error"])**2 for r in null if r["method"]=="KinSeal"}
    for method in sorted(set(r["method"] for r in null)-{"KinSeal"}):
        other={key(r):float(r["error"])**2 for r in null if r["method"]==method}
        common=sorted(set(proposed)&set(other))
        seeds=sorted(set(k[1] for k in common))
        by={s:[k for k in common if k[1]==s] for s in seeds}
        diffs=[]
        for _ in range(1000):
            chosen=rng.choice(seeds,size=len(seeds),replace=True)
            ks=[k for s in chosen for k in by[s]]
            diffs.append(np.sqrt(np.mean([proposed[k] for k in ks]))-np.sqrt(np.mean([other[k] for k in ks])))
        comparisons.append(dict(method=method,n=len(common),
            rmse_difference=float(np.sqrt(np.mean([proposed[k] for k in common]))-np.sqrt(np.mean([other[k] for k in common]))),
            low=float(np.quantile(diffs,.025)),high=float(np.quantile(diffs,.975))))
    with open(ROOT/"results"/"comparisons.json","w") as f:
        json.dump(comparisons,f,indent=2)

if __name__=="__main__":
    main()
