from data import *
import json, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
 "font.family":"DejaVu Sans","font.size":8.5,"axes.titlesize":9.5,
 "axes.labelsize":8.5,"legend.fontsize":7.5,"pdf.fonttype":42,
 "ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False
})
FIG=ROOT/"figures"
FIG.mkdir(exist_ok=True)

def save(fig,name):
 fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.04)
 fig.savefig(FIG/(name+".png"),dpi=220,bbox_inches="tight",pad_inches=.04)
 plt.close(fig)

def architecture():
 fig,ax=plt.subplots(figsize=(7.15,3.35))
 ax.set_xlim(0,12); ax.set_ylim(0,5.6); ax.axis("off")
 def box(x,y,w,h,title,body,color):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03,rounding_size=.12",
   facecolor=color,edgecolor="#334155",linewidth=.8))
  ax.text(x+w/2,y+h*.75,title,ha="center",va="center",fontsize=6.8,weight="bold")
  ax.text(x+w/2,y+h*.34,body.replace("|",chr(10)),ha="center",va="center",fontsize=6.3,linespacing=1.3)
 def arrow(a,b):
  ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,color="#334155",lw=1))

 box(.1,3.85,2.65,1.55,"1. Lock and approve","Causal VAE and analysis|Locked before enrollment|Ethics + public hospitals","#e0ecff")
 box(3.15,3.85,2.65,1.55,"2. Enroll and assign","Exclude historical families|Close enrolled cohort|Reveal committed secrets","#e0ecff")
 box(6.2,3.85,2.65,1.55,"3. Generate controls","Seed determines draws|Set treatment to control|Two auditors reproduce","#e6f4ea")
 box(9.25,3.85,2.65,1.55,"4. Assess agreement","Real control residuals|Family-aware agreement|On-chain borrowing weights","#fff1d6")
 for x in [2.75,5.8,8.85]: arrow((x,4.62),(x+.4,4.62))

 box(9.25,1.55,2.65,1.4,"5a. Fix borrowing","Both groups agree|Retain subgroup weights","#fff1d6")
 box(6.2,1.55,2.65,1.4,"5b. Open fallback","Disagreement detected|Enroll and randomize|16 additional patients","#fde8e8")
 box(3.15,1.55,2.65,1.4,"6. Finalize analysis","Accept treated outcomes|Compute effect and variance|on the trial ledger","#e0ecff")
 box(.1,1.55,2.65,1.4,"7. Clinical review","Hospital investigators|and ethics committee|review the locked result","#eeeeee")
 arrow((10.57,3.85),(10.57,2.95))
 arrow((9.65,3.85),(7.6,2.95))
 arrow((6.2,2.25),(5.8,2.25))
 ax.plot([10.57,10.57,4.47],[1.55,1.05,1.05],color="#334155",lw=1)
 arrow((4.47,1.05),(4.47,1.55))
 arrow((3.15,2.25),(2.75,2.25))
 ax.add_patch(FancyBboxPatch((.1,.05),11.8,.65,boxstyle="round,pad=.02,rounding_size=.1",
  facecolor="#f8fafc",edgecolor="#94a3b8",lw=.8))
 ax.text(6,.375,"Proposed deployment: permissioned consortium within the UAE; source records remain at public hospitals.",
  ha="center",va="center",fontsize=7.3)
 save(fig,"fig1_architecture")

def load_summary():
 with open(ROOT/"results"/"summary.csv") as f:
  rows=list(csv.DictReader(f))
 return {(r["dataset"],r["scenario"],r["effect"],r["method"]):r for r in rows}

SC=["concordant","familial","global_shift","opposing_shift","variance_shift","covariate_shift"]
SL=["Concordant","Familial","Global"+chr(10)+"shift","Opposing"+chr(10)+"shift","Variance"+chr(10)+"shift","Covariate"+chr(10)+"shift"]

def results():
 L=load_summary()
 methods=[
 ("Real controls only","#8c8c8c","o"),
 ("Full synthetic causal VAE","#d97706","s"),
 ("Prognostic adjustment","#7c3aed","^"),
 ("Robust Bayesian borrowing","#0891b2","D"),
 ("KinSeal","#1d4ed8","o")]
 fig,axs=plt.subplots(1,2,figsize=(7.15,3.05),sharey=True)
 for ax,ds,title in zip(axs,["ihdp","diabetes"],["IHDP","Diabetes-based semi-synthetic data"]):
  for m,c,mk in methods:
   vals=[float(L[ds,s,"null",m]["rmse"]) for s in SC]
   ax.plot(range(6),vals,label=m,color=c,marker=mk,ms=3.8,lw=1.8 if m=="KinSeal" else 1.1)
  ax.set_xticks(range(6),SL,fontsize=6.8)
  ax.set_title(title)
  ax.grid(axis="y",alpha=.25)
 axs[0].set_ylabel("RMSE of treatment-effect estimate")
 h,l=axs[0].get_legend_handles_labels()
 fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.02))
 fig.tight_layout(rect=(0,.14,1,1))
 save(fig,"fig2_scenarios")

 fig,axs=plt.subplots(1,2,figsize=(7.15,2.9))
 x=np.arange(6); width=.25
 ms=[("KinSeal","#1d4ed8"),("Global agreement","#0891b2"),("Robust Bayesian borrowing","#d97706")]
 for j,(m,c) in enumerate(ms):
  axs[0].bar(x+(j-1)*width,[float(L["all",s,"null",m]["weight"]) for s in SC],width,label=m,color=c)
 axs[0].set_ylabel("Mean synthetic-control weight")
 axs[0].set_ylim(0,1.05)
 axs[0].set_title("(a) Borrowing under each scenario")
 axs[1].bar(x,[100*float(L["all",s,"null","KinSeal"]["fallback"]) for s in SC],color="#b45353",width=.62)
 axs[1].set_ylabel("Trials entering fallback (%)")
 axs[1].set_ylim(0,105)
 axs[1].set_title("(b) Contract-triggered fallback")
 for ax in axs:
  ax.set_xticks(x,[v.replace(chr(10)," ") for v in SL],fontsize=6.5,rotation=30,ha="right",rotation_mode="anchor")
  ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
 h,l=axs[0].get_legend_handles_labels()
 fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.02))
 fig.tight_layout(rect=(0,.09,1,1))
 save(fig,"fig3_borrowing")

 fig,ax=plt.subplots(figsize=(3.5,2.8))
 ms=["KinSeal","No fallback","Full synthetic causal VAE","Cherry-picked seed","Cherry-picked seed and analysis"]
 labels=["KinSeal","No fallback","Full synthetic","Selected seed","Selected seed"+chr(10)+"and analysis"]
 # Use matched subset for cherry-picking comparison.
 with open(ROOT/"results"/"trials.csv") as f: rows=list(csv.DictReader(f))
 vals=[]
 for m in ms:
  rr=[r for r in rows if r["method"]==m and r["effect"]=="null" and int(r["rep"])<20]
  vals.append(100*np.mean([int(r["reject"]) for r in rr]))
 ax.barh(range(len(ms)),vals,color=["#1d4ed8","#60a5fa","#94a3b8","#f59e0b","#dc2626"])
 ax.axvline(5,color="black",ls="--",lw=.9,label="Nominal 5%")
 ax.set_yticks(range(len(ms)),labels)
 ax.invert_yaxis()
 ax.set_xlabel("Null trials rejecting (%)")
 ax.legend(frameon=False,loc="center right",bbox_to_anchor=(1,.62))
 for i,v in enumerate(vals):
  ax.text(v+.4,i,f"{v:.1f}",va="center",fontsize=7)
 ax.set_xlim(0,max(vals)*1.2)
 fig.tight_layout()
 save(fig,"fig4_selection")

if __name__=="__main__":
 architecture()
 results()
