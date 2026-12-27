import sys, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from models import *
from experiments import add_family_noise

def file_hash(path):
    return __import__("subprocess").check_output(
        ["node","-e",
         "const fs=require('fs');const p=require('path');"
         "let e;try{e=require('ethers')}catch{e=require(p.resolve('.tools/evm/node_modules/ethers'))};"
         "console.log(e.keccak256(fs.readFileSync(process.argv[1])))",str(path)],
        cwd=ROOT,stderr=subprocess_devnull()).decode().strip()

def subprocess_devnull():
    import subprocess
    return subprocess.DEVNULL

def main():
    req=json.load(sys.stdin)
    name=req["dataset"]; scenario=req["scenario"]
    cases=json.load(open(ROOT/"results"/"integration_cases.json"))
    case=cases[name][scenario]
    d=make_dataset(name,0)
    if scenario=="familial":
        d=add_family_noise(d,0)
    path=ROOT/"results"/f"model_{name}_0{'_familial' if scenario=='familial' else ''}.pt"
    if req.get("prepare"):
        if not path.exists():
            h=d["hist"]
            model=fit_cvae(d["X"][h],d["A"][h],d["Y"][h],seed=0,propensity=True)
            torch.save(model.state_dict(),path)
        historical=ROOT/"data"/("ihdp_npci_1.csv" if name=="ihdp" else "diabetes130.zip")
        print(json.dumps(dict(
            modelHash=file_hash(path),
            generationHash=file_hash(ROOT/"src"/"models.py"),
            analysisHash=file_hash(ROOT/"src"/"analysis.py"),
            historicalHash=file_hash(historical))))
        return
    model=CausalVAE(d["X"].shape[1])
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.eval()
    stage=int(req["stage"])
    ix=np.array(case["indices"])[0:64] if stage==0 else np.array(case["indices"])[64:80]
    seed=int(req["seed"],16)%(2**63-1)
    samples=generate(model,d["X"][ix],seed,draws=32)
    print(json.dumps(dict(means=samples.mean(0).astype(float).tolist())))

if __name__=="__main__":
    main()
