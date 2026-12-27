import sys, json, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from analysis import *
from models import CausalVAE, generate
import torch

class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cal={"sigma2":[0.25,0.25],"rho":0.4}

    def test_agreement_decreases_with_shift(self):
        r=np.array([-.5,.5,-.5,.5,-.5,.5,-.5,.5])
        f=np.arange(8)
        a=borrowing_weight(r,f,.25,0)
        b=borrowing_weight(r+1,f,.25,0)
        self.assertGreater(a,b)
        self.assertLessEqual(a,.9)

    def test_family_correlation_increases_variance(self):
        r=np.array([-.5,-.5,.5,.5,-.5,-.5,.5,.5])
        f=np.repeat(np.arange(4),2)
        self.assertGreater(mean_variance(r,f,.25,.6),mean_variance(r,f,.25,0))

    def test_estimator_endpoints(self):
        g=np.repeat([0,1],8)
        arm=np.tile([0,0,1,1,1,1,1,1],2)
        m=np.linspace(-1,1,16)
        y=m+.3+arm*.7
        f=np.arange(16)
        full,_=estimate(y,m,arm,g,f,[1,1],self.cal)
        corrected,_=estimate(y,m,arm,g,f,[0,0],self.cal)
        self.assertAlmostEqual(full,1.)
        self.assertAlmostEqual(corrected,.7)

    def test_generation_is_reproducible(self):
        torch.manual_seed(0)
        model=CausalVAE(3).eval()
        x=np.zeros((5,3),dtype=np.float32)
        a=generate(model,x,12,draws=4)
        b=generate(model,x,12,draws=4)
        c=generate(model,x,13,draws=4)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))

    def test_blockchain_matches_python(self):
        path=ROOT/"results"/"blockchain.json"
        self.assertTrue(path.exists(),"Run contract tests first")
        data=json.loads(path.read_text())
        self.assertTrue(all(t["passed"] for t in data["tests"]))
        self.assertEqual(len(data["integration"]),6)
        comparisons=[]
        for c in data["integration"]:
            y,m=np.array(c["y"]),np.array(c["m"])
            arm,g,f=np.array(c["arm"]),np.array(c["g"]),np.array(c["fam"])
            w=compute_weights(y[:64],m[:64],arm[:64],g[:64],f[:64],c["cal"])
            np.testing.assert_allclose(w,c["initialWeights"],atol=2e-6,rtol=0)
            fb=min(w)<FALLBACK_THRESHOLD
            self.assertEqual(fb,c["fallback"])
            wf=[0. if v<FALLBACK_THRESHOLD else v for v in w] if fb else w
            est,se=estimate(y,m,arm,g,f,wf,c["cal"])
            self.assertAlmostEqual(est,c["estimate"],places=6)
            self.assertAlmostEqual(se**2,c["variance"],places=6)
            comparisons.append(dict(label=c["label"],
                estimate_difference=abs(est-c["estimate"]),
                variance_difference=abs(se**2-c["variance"]),
                weight_difference=float(np.max(np.abs(np.array(w)-c["initialWeights"])))))
        (ROOT/"results"/"consistency.json").write_text(json.dumps(comparisons,indent=2))

if __name__=="__main__":
    unittest.main()
