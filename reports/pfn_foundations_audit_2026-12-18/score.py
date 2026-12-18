import json,numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
def mean(v):return float(np.mean(v))
def boot(df):
 rng=np.random.default_rng(982861)
 g=df['gain_vs_constant'].values/df.outcome_scale.values**2
 b=df.constant_mse.values/df.outcome_scale.values**2
 i=rng.integers(len(df),size=(20000,len(df)))
 return np.round(100*np.r_[g.sum()/b.sum(),np.quantile(g[i].sum(1)/b[i].sum(1),[.025,.975])],3)
def go():
 for r in (json.loads(l) for l in (D/'monitors.jsonl').open()):
  if 'eval_selection_score' not in r:continue
  for panel in ['eval_','eval_smallp_','eval_large_']:
   d=pd.DataFrame(r[panel+'study_diagnostics'])
   out=[];flat=[];zero=[]
   for endpoint,x in d.groupby('endpoint'):
    key=panel+'by_outcome/'+endpoint+'/'
    norm=x.outcome_scale**2
    a=mean(x.cate_mse/norm)**.5
    c=mean(x.constant_mse/norm)**.5
    z=r[key+'study_norm_zero_cate_rmse']
    v=mean(x.true_sd**2/norm)
    g=mean(x.gain_vs_constant/norm)
    assert np.isclose(a/z,r[key+'relative_cate_rmse'],atol=1e-6)
    out.append(a/z);flat.append(c/z);zero.append(v**.5/z)
    if r['step']==5000:
        print(endpoint,len(x),'actual,flat,perfectmean,zero',np.round([a,c,v**.5,z],6),'rel',round(a/z,4),'MSE gain % CI',boot(x),'het skill',round(g/v,4) if v>0 else None,'wins',sum(x.gain_vs_constant>1e-9),'SD true,pred',np.round([v**.5,mean(x.pred_sd**2/norm)**.5],4),'best gain frac',round(max(x.gain_vs_constant/norm)/sum(x.gain_vs_constant/norm),2))
   print(panel,r['step'],'actual flat perfectmean',np.round([mean(out),mean(flat),mean(zero)],5))
if __name__=="__main__":go()
