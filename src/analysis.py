from data import *
from scipy.stats import norm

W_MAX = 0.9
FALLBACK_THRESHOLD = 0.5

def mean_variance(r, fam, sigma2, rho):
    n = len(r)
    d = float(np.mean(r))
    _, inv, counts = np.unique(fam, return_inverse=True, return_counts=True)
    pre = sigma2 / n**2 * np.sum(counts + rho*counts*(counts-1))
    sums = np.bincount(inv, weights=r-d)
    F = len(counts)
    emp = F/(F-1)*np.sum(sums**2)/n**2 if F > 1 else pre
    return float(0.5*pre + 0.5*emp)

def borrowing_weight(r, fam, sigma2, rho, wmax=W_MAX, dispersion=True):
    d = float(np.mean(r))
    v = max(mean_variance(r, fam, sigma2, rho), 1e-10)
    z2 = d*d/v
    w = wmax / (1.0 + (max(z2-1.0, 0.0)/4.0)**2)
    if dispersion:
        q = float(np.mean(r*r))/sigma2
        w /= 1.0 + max(q-1.5, 0.0)**2
    return float(w)

def robust_weight(r, fam, sigma2, rho):
    """Two-component normal mixture: compatible versus skeptical bias prior."""
    d = float(np.mean(r))
    v = max(mean_variance(r, fam, sigma2, rho), 1e-10)
    b2 = 0.5**2
    l0 = norm.pdf(d, scale=np.sqrt(v))
    l1 = norm.pdf(d, scale=np.sqrt(v+b2))
    p = l0/(l0+l1+1e-300)
    # Under the skeptical component, shrink the residual correction only slightly.
    return float(p + (1-p)*v/(v+b2))

def estimate(y, m, arm, g, fam, weights, cal, family_aware=True, bias_penalty=True):
    """ATT-style hybrid estimator. weights[g] is the synthetic-control weight."""
    y=np.asarray(y,float); m=np.asarray(m,float)
    arm=np.asarray(arm,int); g=np.asarray(g,int); fam=np.asarray(fam,int)
    r=y-m
    T=arm==1
    nt=int(T.sum())
    coef=np.zeros(len(y))
    coef[T]=1.0/nt
    extra=0.0
    for k in (0,1):
        tg=(arm==1)&(g==k); cg=(arm==0)&(g==k)
        alpha=tg.sum()/nt
        if alpha==0: continue
        if cg.sum()==0: raise ValueError("No controls in subgroup")
        w=float(weights[k])
        coef[cg]-=alpha*(1-w)/cg.sum()
        d=float(r[cg].mean())
        rho=cal["rho"] if family_aware else 0.0
        vg=mean_variance(r[cg],fam[cg],cal["sigma2"][k],rho)
        extra += alpha**2 * w**2 * (0.25*d**2 + 0.25*vg)
    est=float(np.sum(coef*r))

    centered=np.zeros(len(y))
    scales=np.zeros(len(y))
    for a in (0,1):
        for k in (0,1):
            ix=(arm==a)&(g==k)
            n=int(ix.sum())
            if n==0: continue
            centered[ix]=r[ix]-r[ix].mean()
            emp=float(np.var(r[ix],ddof=1)) if n>1 else cal["sigma2"][k]
            scales[ix]=np.sqrt(0.5*emp+0.5*cal["sigma2"][k])
    _,inv=np.unique(fam,return_inverse=True)
    F=inv.max()+1
    U=np.bincount(inv,weights=coef*centered)
    emp_v=float(F/(F-1)*np.sum(U**2)) if F>1 else 0.0
    cs=coef*scales
    rho=cal["rho"] if family_aware else 0.0
    sf=np.bincount(inv,weights=cs)
    cal_v=float((1-rho)*np.sum(cs**2)+rho*np.sum(sf**2))
    var=0.5*emp_v+0.5*cal_v
    if bias_penalty:
        var += extra
    se=float(np.sqrt(max(var,1e-12)))
    return est,se

def difference(y, arm, g, fam, cal, family_aware=True):
    # Unadjusted stratified comparison; estimate outcome variance from both arms.
    y=np.asarray(y,float)
    sigma2=[]
    for k in (0,1):
        vals=[]
        for a in (0,1):
            v=y[(arm==a)&(g==k)]
            vals.append(float(np.var(v,ddof=1)))
        sigma2.append(max(float(np.mean(vals)),1e-8))
    rawcal=dict(sigma2=sigma2,rho=cal["rho"])
    return estimate(y,np.zeros(len(y)),arm,g,fam,[0.0,0.0],rawcal,
                    family_aware=family_aware,bias_penalty=False)

def compute_weights(y,m,arm,g,fam,cal,mode="subgroup",family_aware=True,dispersion=True):
    r=np.asarray(y)-np.asarray(m)
    rho=cal["rho"] if family_aware else 0.
    c=np.asarray(arm)==0
    if mode=="subgroup":
        return [borrowing_weight(r[c&(g==k)],fam[c&(g==k)],cal["sigma2"][k],rho,
                                 dispersion=dispersion) for k in (0,1)]
    if mode=="global":
        # Pool residuals; use average subgroup variance.
        s2=float(np.mean(cal["sigma2"]))
        w=borrowing_weight(r[c],fam[c],s2,rho,dispersion=dispersion)
        return [w,w]
    if mode=="testpool":
        d=float(r[c].mean())
        s2=float(np.mean(cal["sigma2"]))
        v=mean_variance(r[c],fam[c],s2,rho)
        w=1.0 if abs(d)/np.sqrt(v)<1.645 else 0.0
        return [w,w]
    if mode=="robust":
        s2=float(np.mean(cal["sigma2"]))
        w=robust_weight(r[c],fam[c],s2,rho)
        return [w,w]
    raise ValueError(mode)
