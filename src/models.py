from data import *
import time
import copy
import torch
from torch import nn
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))

class CausalVAE(nn.Module):
    """Conditional latent-variable structural model with separate intervention heads."""
    def __init__(self, d, latent=4, hidden=32, propensity=True):
        super().__init__()
        self.latent = latent
        self.use_propensity = propensity
        self.prior = mlp(d, hidden, 2*latent)
        self.enc = mlp(d+2, hidden, 2*latent)
        self.head0 = mlp(d+latent, hidden, 1)
        self.head1 = mlp(d+latent, hidden, 1)
        self.recon = mlp(latent, hidden, d)
        self.log_noise = nn.Parameter(torch.tensor([-1.0, -1.0]))
        self.linear0 = nn.Linear(d, 1)
        self.linear1 = nn.Linear(d, 1)
        for head in (self.head0, self.head1):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def decode(self, x, z, treatment):
        xz = torch.cat([x, z], -1)
        if treatment:
            return (self.linear1(x) + 0.5*self.head1(xz)).squeeze(-1)
        return (self.linear0(x) + 0.5*self.head0(xz)).squeeze(-1)

    def split(self, v):
        mu, lv = v.chunk(2, dim=-1)
        return mu, lv.clamp(-6, 3)

    def outcome(self, x, z, a):
        return torch.where(a.bool(), self.decode(x, z, 1), self.decode(x, z, 0))

def fit_cvae(X, A, Y, seed=0, epochs=250, propensity=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.tensor(X, dtype=torch.float32)
    a = torch.tensor(A, dtype=torch.float32)
    y = torch.tensor(Y, dtype=torch.float32)
    model = CausalVAE(X.shape[1], propensity=propensity)
    if propensity:
        lr = LogisticRegression(alpha=2.0, max_iter=500).fit(X, A)
        p = np.clip(lr.predict_proba(X)[:, 1], 0.08, 0.92)
        # Stabilized weights for estimating the control and treated outcome surfaces.
        w = np.where(A == 1, A.mean()/p, (1-A.mean())/(1-p))
        w = np.clip(w, 0.25, 4.0)
        w = w / w.mean()
    else:
        w = np.ones(len(X))
    with torch.no_grad():
        for arm, lin in ((0, model.linear0), (1, model.linear1)):
            mask = A == arm
            fit = Ridge(alpha=10.0).fit(X[mask], Y[mask], sample_weight=w[mask])
            lin.weight.copy_(torch.tensor(fit.coef_, dtype=torch.float32)[None])
            lin.bias.fill_(float(fit.intercept_))
    wt = torch.tensor(w, dtype=torch.float32)
    linear_params = list(model.linear0.parameters()) + list(model.linear1.parameters())
    linear_ids = {id(v) for v in linear_params}
    other_params = [v for v in model.parameters() if id(v) not in linear_ids]
    opt = torch.optim.Adam([
        {"params": linear_params, "lr": 0.0002},
        {"params": other_params, "lr": 0.002}
    ], weight_decay=1e-4)
    n = len(X)
    # Internal historical validation only; prospective trial outcomes are never used.
    split = rng.permutation(n)
    nv = max(20, int(0.2*n))
    val, train = split[:nv], split[nv:]
    batch = len(train)
    best = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(train)
        for st in range(0, n, batch):
            ix = perm[st:st+batch]
            xb, ab, yb = x[ix], a[ix], y[ix]
            pm, pv = model.split(model.prior(xb))
            qm, qv = model.split(model.enc(torch.cat([xb, ab[:, None], yb[:, None]], -1)))
            zq = qm + torch.exp(0.5*qv)*torch.randn_like(qm)
            zp = pm + torch.exp(0.5*pv)*torch.randn_like(pm)
            pred_q = model.outcome(xb, zq, ab)
            pred_p = model.outcome(xb, zp, ab)
            ln = model.log_noise.clamp(-3, 1)[ab.long()]
            nll_q = 0.5*(yb-pred_q)**2/torch.exp(2*ln) + ln
            nll_p = (yb-pred_p)**2
            kl = 0.5*(pv-qv + (torch.exp(qv)+(qm-pm)**2)/torch.exp(pv) - 1).sum(-1)
            prior_reg = 0.5*(pm**2 + torch.exp(pv) - 1 - pv).sum(-1)
            rec = ((model.recon(zq)-xb)**2).mean(-1)
            beta = min(1.0, (ep+1)/30)*0.15
            loss = (wt[ix]*(0.25*nll_q + nll_p + beta*kl)).mean() + 0.01*prior_reg.mean() + 0.05*rec.mean()
            penalty = sum((v**2).mean() for v in model.head0.parameters()) + sum((v**2).mean() for v in model.head1.parameters())
            loss = loss + 0.002*penalty
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if (ep+1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                xv = x[val]
                vm, vv = model.split(model.prior(xv))
                # Deterministic latent draws keep checkpoint comparisons stable.
                offsets = torch.tensor([-1.0, 1.0])[:, None, None]
                zv = vm[None] + offsets*torch.exp(0.5*vv)[None]
                av = a[val][None].expand(2, -1)
                pv0 = model.outcome(xv[None].expand(2,-1,-1).reshape(-1,x.shape[1]),
                                    zv.reshape(-1,model.latent), av.reshape(-1)).reshape(2,-1).mean(0)
                score = float((wt[val]*(pv0-y[val])**2).mean())
            if score < best - 1e-5:
                best = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = ep+1
    model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    model.eval()
    return model

@torch.no_grad()
def generate(model, X, seed, draws=32, treatment=0):
    gen = torch.Generator().manual_seed(int(seed) % (2**63-1))
    x = torch.tensor(X, dtype=torch.float32)
    pm, pv = model.split(model.prior(x))
    eps = torch.randn((draws, len(X), model.latent), generator=gen)
    z = pm[None] + torch.exp(0.5*pv)[None]*eps
    xx = x[None].expand(draws, -1, -1)
    mu = model.decode(xx, z, treatment)
    noise = torch.exp(model.log_noise.clamp(-3, 1)[treatment])
    samples = mu + noise*torch.randn(mu.shape, generator=gen)
    return samples.numpy()

class TarNet(nn.Module):
    def __init__(self, d, hidden=32):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d, hidden), nn.Tanh())
        self.h0 = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.h1 = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.l0 = nn.Linear(d, 1)
        self.l1 = nn.Linear(d, 1)
        for h in (self.h0, self.h1):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
    def forward(self, x):
        h = self.shared(x)
        return ((self.l0(x)+0.5*self.h0(h)).squeeze(-1),
                (self.l1(x)+0.5*self.h1(h)).squeeze(-1))

def fit_tarnet(X, A, Y, seed=0, epochs=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = TarNet(X.shape[1])
    with torch.no_grad():
        for arm, lin in ((0,m.l0),(1,m.l1)):
            fit = Ridge(alpha=10).fit(X[A==arm],Y[A==arm])
            lin.weight.copy_(torch.tensor(fit.coef_,dtype=torch.float32)[None])
            lin.bias.fill_(float(fit.intercept_))
    lp = list(m.l0.parameters())+list(m.l1.parameters())
    ids = {id(v) for v in lp}
    opt = torch.optim.Adam([
        {"params":lp,"lr":0.0002},
        {"params":[v for v in m.parameters() if id(v) not in ids],"lr":0.002}
    ],weight_decay=1e-4)
    x = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(Y, dtype=torch.float32)
    a = torch.tensor(A, dtype=torch.bool)
    split=rng.permutation(len(X))
    nv=max(20,int(.2*len(X)))
    val,tr=split[:nv],split[nv:]
    best=float("inf"); state=copy.deepcopy(m.state_dict())
    for ep in range(epochs):
        p0,p1=m(x[tr])
        p=torch.where(a[tr],p1,p0)
        loss=((p-y[tr])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1)%10==0:
            with torch.no_grad():
                p0,p1=m(x[val])
                score=float(((torch.where(a[val],p1,p0)-y[val])**2).mean())
            if score<best:
                best=score; state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    m.eval()
    return m

def fit_baselines(X, A, Y, seed=0):
    c = A == 0
    ridge = Ridge(alpha=10.0).fit(X[c], Y[c])
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.7,
                               random_state=seed, n_jobs=1).fit(X[c], Y[c])
    tar = fit_tarnet(X, A, Y, seed)
    return dict(ridge=ridge, rf=rf, tar=tar, Xc=X[c], Yc=Y[c])

def predict_baselines(b, X):
    with torch.no_grad():
        tar = b["tar"](torch.tensor(X, dtype=torch.float32))[0].numpy()
    dist = ((X[:, None, :]-b["Xc"][None, :, :])**2).sum(-1)
    nn_idx = np.argpartition(dist, kth=4, axis=1)[:, :5]
    return dict(ridge=b["ridge"].predict(X), rf=b["rf"].predict(X), tar=tar,
                knn=b["Yc"][nn_idx].mean(1),
                historical=np.full(len(X), b["Yc"].mean()))
