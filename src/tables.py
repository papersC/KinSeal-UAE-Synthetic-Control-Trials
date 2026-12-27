from data import *
import json,csv

END = ' ' + chr(92)*2

def main():
 with open(ROOT/"results"/"summary.csv") as f:
  rows=list(csv.DictReader(f))
 L={(r["dataset"],r["scenario"],r["effect"],r["method"]):r for r in rows}
 def get(m,s="all",e="null",ds="all"): return L[ds,s,e,m]
 def pct(x): return f"{100*float(x):.1f}"
 out=ROOT/"paper"/"tables"
 out.mkdir(exist_ok=True)

 main_methods=["Real controls only","Balanced RCT","Historical controls","5-NN matching",
 "Ridge synthetic","Random forest synthetic","TARNet synthetic","Full synthetic causal VAE",
 "Prognostic adjustment","Test-then-pool","Robust Bayesian borrowing","Always expanded robust","KinSeal"]
 lines=[]
 for m in main_methods:
  a=get(m);b=get(m,e="active")
  name=r"\textbf{KinSeal}" if m=="KinSeal" else m
  lines.append(f"{name} & {float(a['rmse']):.3f} & {float(a['bias']):+.3f} & {pct(a['reject'])} & {pct(a['coverage'])} & {pct(b['positive'])} & {float(a['controls']):.1f} "+END)
 (out/"main.tex").write_text(chr(10).join(lines)+chr(10))

 lines=[]
 for m in ["No fallback","Global agreement","Ignore family correlation","No propensity weighting","No dispersion check","No bias allowance","Ridge adaptive","KinSeal"]:
  a=get(m);b=get(m,e="active")
  lines.append(f"{m} & {float(a['rmse']):.3f} & {pct(a['reject'])} & {pct(b['positive'])} & {float(a['weight']):.2f} "+END)
 (out/"ablation.tex").write_text(chr(10).join(lines)+chr(10))

 ms=json.load(open(ROOT/"results"/"model_summary.json"))
 lines=[]
 for m in ["Causal VAE","Causal VAE without propensity weights","Ridge","Random forest","TARNet","5-NN matching","Historical mean"]:
  vals=[]
  for ds in ["ihdp","diabetes"]:
   x=next(r for r in ms if r["dataset"]==ds and r["familial"]==0 and r["model"]==m)
   vals.append(f"{x['rmse']:.3f} $\\pm$ {x['rmse_sd']:.3f}")
  name="Causal VAE, unweighted" if "without" in m else m
  lines.append(name+" & "+" & ".join(vals)+END)
 (out/"models.tex").write_text(chr(10).join(lines)+chr(10))

 agg={}
 with open(ROOT/"results"/"trials.csv") as f:
  for r in csv.DictReader(f):
   if r["effect"]=="null" and r["subgroup_error"]:
    agg.setdefault((r["scenario"],r["method"]),[]).append(float(r["subgroup_error"])**2)
 sub={}
 for (s,m),v in agg.items():
  sub.setdefault(s,{})[m]=float(np.sqrt(np.mean(v)))
 (ROOT/"results"/"subgroup_summary.json").write_text(json.dumps(sub,indent=2))
 lines=[]
 for s,label in [("concordant","Concordant"),("familial","Familial"),("global_shift","Global shift"),
                 ("opposing_shift","Opposing shift"),("variance_shift","Variance shift"),("covariate_shift","Covariate shift")]:
  vals=[sub[s][m] for m in ["Full synthetic causal VAE","Robust Bayesian borrowing","Global agreement","KinSeal"]]
  lines.append(label+" & "+" & ".join(f"{v:.3f}" for v in vals)+END)
 (out/"subgroups.tex").write_text(chr(10).join(lines)+chr(10))

 bp=ROOT/"results"/"blockchain.json"
 if bp.exists():
  b=json.load(open(bp))
  labels=[
   ("deploy","Deploy contract"),("propose","Propose protocol"),
   ("enroll_initial_16","Enroll 16 patients"),("revealRandomness_2","Final reveal and randomize"),
   ("attestGeneration_first_stage0","First generation attestation (64)"),
   ("attestGeneration_second_stage0","Second generation attestation"),
   ("assessControls","Compute borrowing weights"),
   ("finalize_initial_64","Finalize 64 patients"),
   ("finalize_fallback_80","Finalize 80 patients")]
  lines=[]
  for k,label in labels:
   if k in b["gas"]:
    lines.append(label+" & "+f"{b['gas'][k]['mean']:,.0f}".replace(",","{,}")+END)
  (out/"gas.tex").write_text(chr(10).join(lines)+chr(10))

if __name__=="__main__":main()
