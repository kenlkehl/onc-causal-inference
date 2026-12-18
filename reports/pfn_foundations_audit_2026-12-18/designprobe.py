"""Use synthetic development tasks and training cohort indexes only."""
import json, math,numpy as np
from pathlib import Path
from types import SimpleNamespace
from oci.tabular_pfn.unified_challenge import clinical_studies
from oci.longitudinal.rich_cache import RichRecordsEpisodeStore as Store
from oci.longitudinal.multimodal_pfn_presets import PRESETS
D=Path(__file__).resolve().parent
c=PRESETS['MultimodalTabularPFN']['train']
cache=Path(c['rich_cache_dir'])
ci=np.load(cache/'train/cohort_index.int32.npy')
cohorts=json.load((cache/'manifest.json').open())['cohorts']
cohort={int(i):np.flatnonzero(ci==i) for i in np.unique(ci)}
cancers={}
for i in cohort:cancers.setdefault(cohorts[i]['cancer'],[]).append(i)
cancer={k:np.concatenate([cohort[i] for i in v]) for k,v in sorted(cancers.items())}
a=SimpleNamespace(num_patients=len(ci),cohorts=cohorts,cohort_to_indices=cohort,cancer_to_indices=cancer)
seed=c['seed']
counts=np.zeros(len(ci),int)
queries=counts.copy()
scopes={}
prior=0
for step in range(1,1501):
    kinds=[0]*2+[1]*3+[2]*3 if step<=250 else [0]+[1]*2+[2]*2+[3]*3
    np.random.default_rng([seed,step,4099]).shuffle(kinds)
    for i,k in enumerate(kinds):
        if k!=1:continue
        rng=np.random.default_rng([seed,step,i,7919])
        n=round(math.exp(rng.uniform(math.log(120),math.log(20000))))
        r,_=Store.episode_rngs(2*(seed*100000+step*100+i+1))
        sel,scope=Store.select_patients(a,r,n,128,.65)
        assert len(sel)==len(np.unique(sel))==n+128
        scopes[scope.split(':')[0]]=scopes.get(scope.split(':')[0],0)+1
        ctx=len(sel)-min(128,max(1,len(sel)//5))
        prior+=int(sum(counts[sel[ctx:]]>0))
        counts[sel]+=1
        queries[sel[ctx:]]+=1
out=dict(counts=counts.sum(),queries=queries.sum(),scopes=scopes,prior=prior,prior_frac=prior/queries.sum(),mean=counts.mean(),centiles=np.percentile(counts,[0,10,50,90,100]).tolist(),n=len(ci),cohorts=len(cohort))
print(out,flush=True)
unique=[]
for j in range(25):
    it=clinical_studies(182151+j,1000,128,widths=(2000,))
    row=next(it)
    x=row['X'][:1000]
    ids=np.flatnonzero(np.all(np.isnan(x)|(x==0)|(x==1),axis=0)&(np.nanmax(x,0)==1)&(np.nanmin(x,0)==0))
    hit=False
    if len(ids)==1:
        xx=x[:,ids[0]]
        hit=np.all(np.isnan(xx)|(xx==row['group'][:1000]))
    unique.append(int(hit))
out['unique_binary_hits']=sum(unique)
print(sum(unique))
(D/'designprobe.json').write_text(json.dumps(out,indent=2,default=int))
