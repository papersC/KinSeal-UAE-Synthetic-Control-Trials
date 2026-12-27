from models import *
from analysis import *
import json, pickle, argparse, hashlib

SCENARIOS = ["concordant", "familial", "global_shift", "opposing_shift", "variance_shift", "covariate_shift"]

def family_structure(g, rng, clustered):
    fam=np.empty(len(g),dtype=int)
    f=0
    for k in (0,1):
        ix=rng.permutation(np.flatnonzero(g==k))
        pos=0
        while pos<len(ix):
            size=int(rng.choice([1,2,3],p=[.3,.4,.3])) if clustered else 1
            fam[ix[pos:pos+size]]=f
            f+=1; pos+=size
    return fam

def add_family_noise(d, seed):
    """Create a separate familial version of historical data."""
    rng=np.random.default_rng(5000+seed)
    out={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in d.items()}
    n=len(d["X"])
    fam=family_structure(d["g"],rng,True)
    effect=rng.normal(0,.45,fam.max()+1)[fam]
    out["fam"]=fam
    for k in ("Y","Y0","Y1","mu0","mu1"):
        out[k]=out[k]+effect
    return out

def calibrate(d, seed):
    rng=np.random.default_rng(7000+seed)
    h=d["hist"]
    fam=d.get("fam",np.arange(len(d["X"])))
    unique=rng.permutation(np.unique(fam[h]))
    vf=set(unique[:max(1,int(.25*len(unique)))].tolist())
    mask=np.array([f in vf for f in fam[h]])
    va,tr=h[mask],h[~mask]
    # Calibration uses a ridge model fitted only to historical controls.
    c=tr[d["A"][tr]==0]
    fit=Ridge(alpha=10).fit(d["X"][c],d["Y"][c])
    vc=va[d["A"][va]==0]
    res=d["Y"][vc]-fit.predict(d["X"][vc])
    overall=float(np.mean(res**2))
    sigma2=[]
    for k in (0,1):
        rr=res[d["g"][vc]==k]
        sigma2.append(float((np.sum(rr**2)+5*overall)/(len(rr)+5)))
    sigma2=[max(v,.02) for v in sigma2]
    pairs=[]
    for f in np.unique(fam[vc]):
        rr=res[fam[vc]==f]
        for i in range(len(rr)):
            for j in range(i+1,len(rr)):
                pairs.append(rr[i]*rr[j])
    rho=float(np.clip(np.mean(pairs)/overall,0,.8)) if pairs else 0.
    return dict(sigma2=sigma2,rho=rho)

def select_trial(d,rng,scenario):
    pool=d["test"]
    chosen=[]
    reserve=[]
    for k in (0,1):
        ix=pool[d["g"][pool]==k].copy()
        if scenario=="covariate_shift":
            # Prefer higher values of the first standardized covariate.
            score=d["X"][ix,0]
            p=np.exp(np.clip(score,-3,3))
            p/=p.sum()
            pick=rng.choice(ix,size=40,replace=False,p=p)
        else:
            pick=rng.choice(ix,size=40,replace=False)
        chosen.extend(pick[:32].tolist())
        reserve.extend(pick[32:].tolist())
    return np.array(chosen),np.array(reserve)

def randomize(g,rng,ncontrol=8):
    arm=np.ones(len(g),int)
    for k in (0,1):
        ix=np.flatnonzero(g==k)
        arm[rng.choice(ix,size=ncontrol,replace=False)]=0
    return arm

def run_one(name,seed,reps=40):
    base=make_dataset(name,seed)
    records=[]
    model_rows=[]
    saved={}
    for family_mode in (False,True):
        d=add_family_noise(base,seed) if family_mode else base
        h=d["hist"]; t=d["test"]
        start=time.time()
        model=fit_cvae(d["X"][h],d["A"][h],d["Y"][h],seed=seed,propensity=True)
        train_time=time.time()-start
        cal=calibrate(d,seed)
        b=fit_baselines(d["X"][h],d["A"][h],d["Y"][h],seed=seed)
        bp=predict_baselines(b,d["X"])
        no_prop=fit_cvae(d["X"][h],d["A"][h],d["Y"][h],seed=seed,propensity=False)
        full=generate(model,d["X"],seed+123,draws=32)
        nop=generate(no_prop,d["X"],seed+123,draws=32).mean(0)
        pred=full.mean(0)
        from scipy.stats import wasserstein_distance
        model_rows.append(dict(dataset=name,seed=seed,familial=int(family_mode),
            model="Causal VAE",rmse=float(np.sqrt(np.mean((pred[t]-d["mu0"][t])**2))),
            bias=float(np.mean(pred[t]-d["mu0"][t])),
            wasserstein=float(wasserstein_distance(full[:,t].ravel(),d["Y0"][t])),
            train_seconds=train_time,best_epoch=int(model.best_epoch)))
        for k,label in [("ridge","Ridge"),("rf","Random forest"),("tar","TARNet"),("knn","5-NN matching"),("historical","Historical mean")]:
            model_rows.append(dict(dataset=name,seed=seed,familial=int(family_mode),model=label,
                rmse=float(np.sqrt(np.mean((bp[k][t]-d["mu0"][t])**2))),
                bias=float(np.mean(bp[k][t]-d["mu0"][t])),wasserstein=None,train_seconds=None,best_epoch=None))
        model_rows.append(dict(dataset=name,seed=seed,familial=int(family_mode),model="Causal VAE without propensity weights",
            rmse=float(np.sqrt(np.mean((nop[t]-d["mu0"][t])**2))),
            bias=float(np.mean(nop[t]-d["mu0"][t])),wasserstein=None,train_seconds=None,best_epoch=int(no_prop.best_epoch)))

        scenarios=["familial"] if family_mode else [s for s in SCENARIOS if s!="familial"]
        for scenario in scenarios:
            for rep in range(reps):
                rng=np.random.default_rng(100000+seed*10000+rep*17+SCENARIOS.index(scenario)*1000)
                ix,resix=select_trial(d,rng,scenario)
                allix=np.concatenate([ix,resix])
                g=d["g"][allix].copy()
                fam=family_structure(g,rng,family_mode)
                y0=d["Y0"][allix].copy()
                if scenario=="global_shift":
                    y0 += .7
                elif scenario=="opposing_shift":
                    y0 += np.where(g==0,.7,-.7)
                elif scenario=="variance_shift":
                    y0 += rng.normal(0,.9,len(y0))
                arm=np.concatenate([randomize(g[:64],rng,8),randomize(g[64:],rng,4)])
                gen_seed=int(rng.integers(0,2**31-1))
                samples=generate(model,d["X"][allix],gen_seed,draws=32)
                m=samples.mean(0).astype(float)

                for effect_name,effect in [("null",0.0),("active",.5)]:
                    # Set the same additive treatment effect for every patient in inferential trials.
                    y=y0+arm*effect
                    n=64
                    sl=slice(0,n)
                    yy,mm,aa,gg,ff=y[sl],m[sl],arm[sl],g[sl],fam[sl]

                    def subgroup_error(predvec,weights,expanded=False):
                        nuse=80 if expanded else 64
                        yy2,aa2,gg2=y[:nuse],arm[:nuse],g[:nuse]
                        pp=predvec[:nuse]
                        errs=[]
                        for k in (0,1):
                            tt=(aa2==1)&(gg2==k); cc=(aa2==0)&(gg2==k)
                            est=np.mean(yy2[tt]-pp[tt])-(1-weights[k])*np.mean(yy2[cc]-pp[cc])
                            errs.append((est-effect)**2)
                        return float(np.sqrt(np.mean(errs)))

                    def record(method, result, weights, controls=16, total=64, truth=effect, fallback=0, suberr=None):
                        est,se=result
                        records.append(dict(dataset=name,seed=seed,scenario=scenario,rep=rep,
                            effect=effect_name,method=method,estimate=float(est),se=float(se),
                            truth=float(truth),error=float(est-truth),
                            reject=int(abs(est)>1.96*se),
                            positive=int(est>1.96*se),
                            covered=int(abs(est-truth)<=1.96*se),
                            weight=float(np.mean(weights)),controls=int(controls),total=int(total),
                            fallback=int(fallback),subgroup_error=suberr))

                    def hybrid(method,predvec,mode="subgroup",fixed=None,family_aware=True,dispersion=True,bias_penalty=True):
                        p=predvec[allix] if len(predvec)==len(d["X"]) else predvec
                        p=p[:64]
                        w=fixed if fixed is not None else compute_weights(yy,p,aa,gg,ff,cal,mode,family_aware,dispersion)
                        out=estimate(yy,p,aa,gg,ff,w,cal,family_aware=family_aware,bias_penalty=bias_penalty)
                        record(method,out,w,suberr=subgroup_error(p,w))

                    record("Real controls only",difference(yy,aa,gg,ff,cal),(0,0),suberr=subgroup_error(np.zeros(64),[0,0]))
                    bal=randomize(gg,np.random.default_rng(gen_seed+1),16)
                    yb=y0[:64]+bal*effect
                    record("Balanced RCT",difference(yb,bal,gg,ff,cal),(0,0),controls=32)

                    hybrid("Historical controls",bp["historical"],fixed=[1,1])
                    hybrid("5-NN matching",bp["knn"],fixed=[1,1])
                    hybrid("Ridge synthetic",bp["ridge"],fixed=[1,1])
                    hybrid("Random forest synthetic",bp["rf"],fixed=[1,1])
                    hybrid("TARNet synthetic",bp["tar"],fixed=[1,1])
                    hybrid("Full synthetic causal VAE",m,fixed=[1,1])
                    hybrid("Prognostic adjustment",m,fixed=[0,0])
                    hybrid("Test-then-pool",m,mode="testpool")
                    hybrid("Robust Bayesian borrowing",m,mode="robust")
                    hybrid("Ridge adaptive",bp["ridge"],mode="subgroup")

                    w=compute_weights(yy,mm,aa,gg,ff,cal,"subgroup",True,True)
                    initial=estimate(yy,mm,aa,gg,ff,w,cal)
                    record("No fallback",initial,w,suberr=subgroup_error(m,w))
                    fallback=int(min(w)<FALLBACK_THRESHOLD)
                    if fallback:
                        wf=[0.0 if w[k]<FALLBACK_THRESHOLD else w[k] for k in (0,1)]
                        # Include every fallback participant in the final analysis.
                        final=estimate(y,m,arm,g,fam,wf,cal)
                        record("KinSeal",final,wf,controls=24,total=80,fallback=1,suberr=subgroup_error(m,wf,True))
                    else:
                        wf=w
                        final=initial
                        record("KinSeal",final,w,suberr=subgroup_error(m,w))

                    hybrid("Global agreement",m,mode="global")
                    # Always-expanded comparison uses the same maximum enrollment.
                    ew=compute_weights(y,m,arm,g,fam,cal,"robust")
                    record("Always expanded robust",estimate(y,m,arm,g,fam,ew,cal),ew,
                           controls=24,total=80,fallback=1,suberr=subgroup_error(m,ew,True))
                    hybrid("Ignore family correlation",m,mode="subgroup",family_aware=False)
                    hybrid("No propensity weighting",nop,mode="subgroup")
                    hybrid("No dispersion check",m,mode="subgroup",dispersion=False)
                    hybrid("No bias allowance",m,mode="subgroup",bias_penalty=False)

                    if effect_name=="null" and rep<20:
                        # Cherry-picking experiment: candidate seeds and analysis choices.
                        candidates=[]
                        for j in range(12):
                            cm=generate(model,d["X"][ix],gen_seed+100+j,draws=32).mean(0)
                            e0=estimate(yy,cm,aa,gg,ff,[1,1],cal)
                            candidates.append((e0[0]/e0[1],e0,cm))
                        best=max(candidates,key=lambda z:z[0])
                        record("Cherry-picked seed",best[1],[1,1])
                        record("Single-seed full synthetic",candidates[0][1],[1,1])

                        analyses=[]
                        for _,_,cm in candidates:
                            for mode in ("full","testpool","global","subgroup","adjusted"):
                                if mode=="full": cw=[1.,1.]
                                elif mode=="adjusted": cw=[0.,0.]
                                else: cw=compute_weights(yy,cm,aa,gg,ff,cal,mode)
                                ee=estimate(yy,cm,aa,gg,ff,cw,cal)
                                analyses.append((ee[0]/ee[1],ee,cw))
                        ba=max(analyses,key=lambda z:z[0])
                        record("Cherry-picked seed and analysis",ba[1],ba[2])

                    if seed==0 and rep==0 and scenario in ("concordant","familial","opposing_shift") and effect_name=="active":
                        saved[scenario]=dict(
                            y=y.tolist(),m=m.tolist(),arm=arm.tolist(),g=g.tolist(),fam=fam.tolist(),
                            cal=cal,weights=w,final_weights=wf,fallback=fallback,
                            initial=list(initial),final=list(final),
                            indices=allix.tolist(),gen_seed=gen_seed)
        if family_mode==False:
            torch.save(model.state_dict(),ROOT/"results"/f"model_{name}_{seed}.pt")
    return records,model_rows,saved

def write_csv(path,rows):
    with open(path,"w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,default=5)
    ap.add_argument("--reps",type=int,default=40)
    args=ap.parse_args()
    all_records=[]; all_models=[]; saved={}
    start=time.time()
    for seed in range(args.seeds):
        for name in ("ihdp","diabetes"):
            r,m,s=run_one(name,seed,args.reps)
            all_records.extend(r); all_models.extend(m)
            if s: saved[name]=s
            print(name,seed,"records",len(all_records),"elapsed",round(time.time()-start,1),flush=True)
    write_csv(ROOT/"results"/"trials.csv",all_records)
    write_csv(ROOT/"results"/"models.csv",all_models)
    with open(ROOT/"results"/"integration_cases.json","w") as f:
        json.dump(saved,f,indent=2)
    with open(ROOT/"results"/"run_metadata.json","w") as f:
        json.dump(dict(seeds=args.seeds,reps=args.reps,seconds=time.time()-start,
                       torch=torch.__version__,numpy=np.__version__),f,indent=2)

if __name__=="__main__":
    main()
