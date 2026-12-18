import gzip
# Reconstruct exposure using the production steps and draws from the log.
import json,numpy as np,sys,time,hashlib
from pathlib import Path
from multiprocessing import Pool
from oci.tabular_pfn.prior import PriorConfig,sample_tabular_study
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.outcomes import evaluation_scale
D=Path(__file__).resolve().parent
prior=PriorConfig(**get_preset('SparseTabularCausalPFN')['prior'])
def one(job):
 seed,n,gain=job
 e=sample_tabular_study(int(seed),n+128,n_ctx=n,prior=prior)
 m=e['meta']; x=e['X'];t=e['t']; f=e['true_propensity']; ot=m['outcome_type']; y0=e['true_y0']
 T,Y,H=[set(m['support'][k]) for k in ('t','y','tau')]
 C=T&(Y|H)
 u=1 if ot!='continuous' else m['noise_unit']
 unit=evaluation_scale(ot,e['y'][:n])
 d=e['true_ite'].astype(float)/unit
 q=d[n:]
 band={'binary':.03,'continuous':.2,'rmst':.03}[ot]
 tn=e['true_ite']/u
 unique=(0,0.,0.,0.,0.)
 # Lower bound on squared error per row among identical vectors of visible X within a study.
 if x.shape[1]<=24:
    vals=x[n:].copy()
    _,ids,c=np.unique(np.nan_to_num(vals,nan=-1.e25),axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    var=lambda a:np.mean((a-(np.bincount(ids,weights=a)/c)[ids])**2)
    unique=((c[ids]>1).mean(),var(q),var(y0[n:]/unit),var(f[n:]),len(c))
 def missing(cols):
    return e['M'][n:,list(cols)].any(1).mean() if cols else 0.
 def mass(a):return float(np.mean(a))
 # Measure effect change at the structural input, in natural observation units.
 m_obs=e["M"]
 binary=x.shape[1]==1 and m['single_binary'] and np.isfinite(x).all() and np.ptp(x)>0
 qs=np.abs(d[n:])
 # Effective target scales by endpoint; no conditioning on observed outcomes beyond training standardization.
 return dict(seed=seed,n=n,p=x.shape[1],ot=ot,law=m['effect_structure'],scale=m['treatment_scale'],observed_ate=mass(e['y'][:n][t[:n]==1])-mass(e['y'][:n][t[:n]==0]) if np.ptp(t[:n]) else 0,
  rand=m['randomized'],conf=len(C),hidden=m['unmeasured'],extract=m['extraction'],missing=m['missingness'],heavy=m['heavy_missingness'],c_miss=missing(C),m_miss=missing(H),
  allmiss=missing(T|Y|H),tcols=len(T),ycols=len(Y),mods=len(H),union=len(T|Y|H),puremods=len(H-Y-T),allpure=int(bool(H) and not H&(Y|T)),dense=m['dense'],needle=m['needle'],
  ops=','.join(m['operators']['tau']),binary=binary,coef=m.get("effect_multiplier",1),margin=m.get("risk_margin",0),
  y0sd=np.std(y0/u),psd=np.std(f),smallarm=min(t[:n].mean(),1-t[:n].mean()),badp=mass((f<.05)|(f>.95)),
  pure_ate=np.mean(tn),sd=np.std(tn),hr=m.get('rmst',{}).get("pattern",""),sign=mass(tn>1e-7)>0 and mass(tn< -1e-7)>0,minor=min(mass(tn>1e-7),mass(tn< -1e-7)),reversal=min(mass(tn>band),mass(tn<-band)),
  gain=gain,het=np.var(q),energy=mass(q*q),ate2=q.mean()**2,no_support=mass(qs<1e-6),dup=unique[0],floor=unique[1],armfloor=unique[2],pfloor=unique[3],p0=mass(y0/u),scale_y=unit,noise=u,
  eff_n=n*np.mean(f[:n]*(1-f[:n])), complete=mass(m_obs==0),n_covered=sum(np.sum(m_obs[:n,list(H)]==0,axis=0)<8),
  # Heuristic if a model knew the correct modifier function up to a common coefficient.
  proxy_snr=np.sqrt(n*mass(f[:n]*(1-f[:n])))*np.std(tn)/(np.sqrt(max(.00001,mass(y0*(1-y0)))) if ot=='binary' else 1.),
  null_y=m['flat_baseline'],treatment=m['assignment_strength'],censor=m.get('rmst',{}).get('censoring',''),rmst_h=m.get('horizon_days',0),ite_days=m.get('ite_sd_days',0.), event=mass(e.get("event",[-1])))
if __name__=='__main__':
 rows=[json.loads(x) for x in gzip.open(D/'draws.jsonl.gz','rt')]
 sizes=np.rint(np.exp(np.random.default_rng(42).uniform(np.log(80),np.log(20000),(len(rows),12)))).astype(int)
 jobs=[]
 for i,r in enumerate(rows):
    assert round(sizes[i].sum())==round(r['mean_n_ctx']*12)
    for j in range(12):
        seed=4200000+2*(12*(i+1)+j)
        jobs.append((seed,int(sizes[i,j]),r['study_norm_gain_vs_constant'][str(seed)]))
 order=np.random.default_rng(1918).permutation(len(jobs))
 with Pool(7) as pool, open(D/'prefix.jsonl','w') as f:
    start=time.time()
    for i,rec in enumerate(pool.imap(one,[jobs[j] for j in order[:int(sys.argv[1])]],chunksize=4)):
        print(json.dumps(rec,default=lambda x:x.item(),allow_nan=False),file=f)
        if i%200==0:
            print(i,round(time.time()-start,2))
            f.flush()
