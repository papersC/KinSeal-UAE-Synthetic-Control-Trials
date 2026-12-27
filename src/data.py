import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def load_ihdp(seed):
    k = seed % 5 + 1
    a = np.loadtxt(ROOT / "data" / f"ihdp_npci_{k}.csv", delimiter=",")
    X = a[:, 5:].copy()
    # Binary covariate 6 (column index) defines a prespecified baseline subgroup.
    g = (X[:, 5] > np.median(X[:, 5])).astype(int)
    if min(np.bincount(g, minlength=2)) < 150:
        candidates = [j for j in range(6, X.shape[1]) if min(np.bincount(X[:, j].astype(int), minlength=2)) >= 150]
        g = X[:, candidates[0]].astype(int)
    return dict(X=X, A=a[:, 0].astype(int), Y=a[:, 1].copy(),
                Y0=a[:, 3].copy(), mu0=a[:, 3].copy(), mu1=a[:, 4].copy(), g=g, raw=a)

_DIAB = None
def diabetes_base():
    global _DIAB
    if _DIAB is not None:
        return _DIAB
    seen, rows = set(), []
    with open(ROOT / "data" / "diabetic_data.csv") as f:
        for r in csv.DictReader(f):
            if r["patient_nbr"] in seen:
                continue
            seen.add(r["patient_nbr"])
            age = int(r["age"][1:].split("-")[0]) + 5
            rows.append([
                age, float(r["gender"] == "Female"), float(r["time_in_hospital"]),
                float(r["num_lab_procedures"]), float(r["num_medications"]),
                float(r["number_inpatient"]), float(r["number_diagnoses"]),
                float(r["insulin"] != "No")
            ])
    _DIAB = np.asarray(rows, dtype=float)
    return _DIAB

def standardize(X, idx):
    mu = X[idx].mean(0)
    sd = X[idx].std(0)
    sd[sd < 1e-8] = 1
    return np.clip((X - mu) / sd, -5, 5).astype(np.float32)

def make_dataset(name, seed):
    """Return historical and held-out pools. Family identifiers are simulated."""
    rng = np.random.default_rng(1000 + seed)
    if name == "ihdp":
        d = load_ihdp(seed)
        X, g = d["X"], d["g"]
        n = len(X)
        perm = rng.permutation(n)
        nh = int(0.65 * n)
        h, t = perm[:nh], perm[nh:]
        Xs = standardize(X, h)
        raw = d["raw"]
        # IHDP columns: treatment, factual, counterfactual, mu0, mu1.
        y0 = np.where(d["A"] == 0, raw[:, 1], raw[:, 2])
        y1 = np.where(d["A"] == 1, raw[:, 1], raw[:, 2])
        center = d["Y"][h].mean()
        scale = d["Y"][h].std()
        out = dict(X=Xs, g=g, A=d["A"], Y=(d["Y"]-center)/scale,
                   Y0=(y0-center)/scale, Y1=(y1-center)/scale,
                   mu0=(d["mu0"]-center)/scale, mu1=(d["mu1"]-center)/scale,
                   hist=h, test=t)
        return out

    if name == "diabetes":
        base = diabetes_base()
        idx = rng.choice(len(base), size=2400, replace=False)
        X = base[idx].copy()
        n = len(X)
        nh = 1500
        h, t = np.arange(nh), np.arange(nh, n)
        Xs = standardize(X, h)
        z = Xs
        g = (X[:, 0] >= 70).astype(int)
        mu0 = (0.45*z[:, 2] + 0.30*z[:, 4] + 0.25*np.tanh(z[:, 5])
               + 0.30*np.sin(1.3*z[:, 0]) + 0.20*z[:, 3]*z[:, 7]
               + 0.20*z[:, 6])
        tau = 0.45 + 0.15*np.tanh(z[:, 0]) - 0.10*z[:, 1]
        mu1 = mu0 + tau
        p = sigmoid(-0.2 + 0.9*z[:, 2] + 0.6*z[:, 4] - 0.5*z[:, 0])
        A = (rng.random(n) < p).astype(int)
        e0 = rng.normal(0, 0.55, n)
        e1 = rng.normal(0, 0.55, n)
        y0, y1 = mu0 + e0, mu1 + e1
        Y = np.where(A == 1, y1, y0)
        center, scale = Y[h].mean(), Y[h].std()
        return dict(X=Xs, g=g, A=A, Y=(Y-center)/scale,
                    Y0=(y0-center)/scale, Y1=(y1-center)/scale,
                    mu0=(mu0-center)/scale, mu1=(mu1-center)/scale,
                    hist=h, test=t)
    raise ValueError(name)
