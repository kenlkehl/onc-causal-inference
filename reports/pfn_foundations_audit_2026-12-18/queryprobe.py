"""Hold the actual X in every context row and the first query fixed.
Replace the other 127 query covariate vectors, with no treatment or labels supplied."""
from pathlib import Path
import numpy as np,json,time
from causal_programs.unified import draw_mechanism,render
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.program_prior import load_library
from multiprocessing import Pool
D=Path(__file__).resolve().parent
LIB=load_library(get_preset('SparseTabularCausalPFN')['prior']['library_path'])
def work(job):
 n,seed=job
 rng=np.random.default_rng([seed,413])
 x=rng.normal(size=(n+128,8))
 def run(x):
    m=draw_mechanism(LIB,seed,x,n_ctx=n,table_width=8)
    return render(m,"binary")
 e=run(x)
 fresh=rng.normal(size=(127,8))
 records=[]
 for key,delta in (("iid",0),("shift",1)):
    xx=x.copy()
    xx[n+1:]=fresh+delta
    other=run(xx)
    def diff(key):return abs(other[key][:n]-e[key][:n])
    records.append(dict(n=n,seed=seed,kind=key,law=e["meta"]["effect_structure"],scale=e["meta"]["treatment_scale"],factual=diff("y").mean(),assigned=diff("t").mean(),control=diff("true_y0").mean(),cate=diff("true_ite").mean(),qdiff=abs(other["true_ite"][n]-e["true_ite"][n]),p=diff("true_propensity").mean(),support=e["meta"]["support"]!=other["meta"]["support"]))
 return records
if __name__=="__main__":
 with Pool(4) as pool, open(D/'queryprobe.jsonl','w') as f:
    jobs=[(n,89115013+2*j) for j in range(512) for n in (80,800,5000)]
    for rr in pool.imap(work,jobs,chunksize=3):
        for r in rr:print(json.dumps(r,default=lambda x:x.item()),file=f)
