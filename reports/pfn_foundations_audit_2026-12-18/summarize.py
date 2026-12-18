"""Rebuild audit tables and figures. Only the synthetic logs in this folder are read."""
import gzip,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from score import boot
D=Path(__file__).resolve().parent
def load(name):
    f=D/(name+'.jsonl')
    with (f.open() if f.exists() else gzip.open(str(f)+'.gz','rt')) as it:
        return pd.DataFrame([json.loads(l) for l in it])
def save(df,name):
    df.to_csv(D/(name+'.csv'),float_format='%.9g')
    return df
types=['binary','continuous','rmst']
tables=[]
for line in (D/'monitors.jsonl').open():
    r=json.loads(line)
    for prefix in ['eval_','eval_large_','eval_smallp_']:
        for ot,x in pd.DataFrame(r[prefix+'study_diagnostics']).groupby('endpoint'):
            k=prefix+'by_outcome/'+ot+'/'
            scale=x.outcome_scale
            z=r[k+'study_norm_zero_cate_rmse']
            rmse=(x.cate_mse.div(scale**2).mean())**.5
            flat=(x.constant_mse.div(scale**2).mean())**.5
            perf=((x.true_sd/scale)**2).mean()**.5
            pt,lo,hi=boot(x)
            tables.append(dict(step=r['step'],panel=prefix,ot=ot,n=len(x),varying=sum(~x.null_cohort),personal=rmse,flat=flat,true_average=perf,zero=z,
              selection=rmse/z,flat_score=flat/z,oracle_score=perf/z,percent_gain=pt,lo=lo,hi=hi,
              corr=r.get(k+'within_study_cate_pearson'),pred_sd=((x.pred_sd/scale)**2).mean()**.5))
scores=save(pd.DataFrame(tables).set_index(['panel','step','ot']),'monitor_detail')
a=save(scores.loc['eval_'].groupby(level='step')[['selection','flat_score','oracle_score']].mean(),'selection')
print('fraction retained',((1-a.flat_score)/(1-a.selection)).round(4))
d=load('prefix')
d['step']=(d.seed-4200000)//24
d['epi']=d.ops.str.contains("epistasis")
d['product']=d.ops.str.contains("product")
d['offer']=[np.random.default_rng([int(s),0x48494E54]).random()<.5 for s in d.seed]
assert len(d)==d.seed.nunique()==12000
out=[]
for k,x in d.groupby('ot'):
    y=x[x.p<=24]
    out.append(dict(endpoint=k,n=len(x),energy_within=x.het.sum()/x.energy.sum(),top10=x.het.nlargest(int(.1*len(x))).sum()/x.het.sum(),
        sign=x.sign.mean(),balanced=(x.minor>=.1).mean(),material=(x.reversal>=.1).mean(),narrow=len(y),
        conflicting=(y.floor>1.e-10).sum(),floor=y.floor.sum()/y.het.sum(),median_sd=x.sd.median(),weak=(x.sd<.01).mean()))
save(pd.DataFrame(out).set_index('endpoint'),'coverage')
print('missing',d.hidden.mean(),d[d.conf>0].c_miss.mean(),d[d.mods>0].m_miss.mean(),d.allmiss.mean())
print('modifiers',sum(d.mods>0),d.allpure.sum(),sum(d.epi))
for mask in [d.epi,d.epi|d['product']]:
    e=d[mask&(d.mods==2)]
    print('two modifiers',len(e),e.allpure.sum(),sum((e.allpure>0)&(e.reversal>=.1)))
print('binary single column',d[d.binary&(d.ot=='binary')].groupby(['scale','law']).size())
print('nonzero binary designs',d[(d.ot=='binary')&(d.law!='zero')].groupby('scale').coef.agg([lambda x:(x<.9999).mean(),lambda x:(x<.5).mean()]))
x=d[d.step>2000]
out=[]
for k,z in x.groupby(['ot',x.n>=1000]):
    y=z[~z.offer]
    out.append(dict(ot=k[0],at_least_1000=k[1],studies=len(z),skill=z.gain.sum()/z.het.sum(),no_hint_draws=len(y),no_hint_skill=y.gain.sum()/y.het.sum()))
save(pd.DataFrame(out).set_index(['ot','at_least_1000']),'training')
q=load('queryprobe')
save(q.assign(change=q.factual>0,shiftq=q.qdiff>.01,p95=q.qdiff).groupby(["n","kind"]).agg(dict(factual="mean",assigned="mean",qdiff="mean",change="mean",shiftq="mean",p95=lambda x:x.quantile(.95),support="sum")),'query_dependence')
d=pd.concat([load('panels0'),load('panels1')],ignore_index=True)
assert len(d)==768
for k in ['ard','cells']:
    for j in ['mse','cov']:
        d[k+j]=d[k].apply(lambda a:a[j] if a else np.nan)
def tabulate(d,keys):
    g=d.groupby(keys)
    assert (g.size()==12).all()
    m=g.mean(numeric_only=True)
    keep=m.het>1e-10
    tab=pd.DataFrame(index=m.index)
    for j in ['', 'ard','cells']:
        if j+'cov' in m:
            tab[j+'recovery']=m[j+'cov']/m.het.where(keep)
            tab[j+'rmse']=m[j+'mse']**.5
    tab['skill']=1-m.cmse/m.het.where(keep)
    tab['true_sd']=m.het**.5
    tab['pred_sd']=m.phet**.5
    tab['bias']=m.bias
    for key in ['pair','mod','att','mae_change','gate','absz']:
        if key in m:tab[key]=m[key]
    if 'max_change' in m:tab['max_change']=g.max_change.max()
    return tab
b=save(tabulate(d,['ot','law','obs','p','v']),'stress')
if (D/'gates.jsonl.gz').exists() or (D/'gates.jsonl').exists():
    w=load('gates')
    w['ardcov']=w.ard.apply(lambda a:a['cov'])
    w['ardmse']=w.ard.apply(lambda a:a['mse'])
    w['absz']=w.z.abs()
    g=save(tabulate(w,['ot','law','v']),'gates')
    for ot in types:
        assert np.isclose(g.loc[(ot,'pair','base'),'rmse'],b.loc[(ot,'pair',0,3,'base'),'rmse'],atol=1e-5)
    print(g.xs('pair',level='law').round(4).to_string())
if (D/'nulls.jsonl.gz').exists() or (D/'nulls.jsonl').exists():
    u=load('nulls')
    assert len(u)==160
    u['gap2']=u.gap**2
    u['bias2']=u.pate**2
    u['adj2']=u.adjusted**2
    u['sq']=u.rmse**2
    m=u.groupby(['obs','v']).mean(numeric_only=True)
    m[['gap_rms','ate_rmse','adjusted_rmse','individual_rmse']]=m[['gap2','bias2','adj2','sq']]**.5
    save(m,'confounding')
    print(m[['crude','adjusted','pate','ard','gap','ate_rmse','adjusted_rmse']].round(4))
    for k in ['pate','adjusted','ard','gap','adjusted_gap']:
        contrasts=u[u.v=='base'].pivot(index='seed',columns='obs',values=k)
        x=(contrasts[1]-contrasts[-1])/2
        samples=np.random.default_rng(9818).choice(x,(20000,len(x))).mean(1)
        print(k,'half difference',x.mean(),np.quantile(samples,[.025,.975]))
ex=load('exact')
assert len(ex)==18
assert np.allclose(ex.crude,.15*ex.obs)
ex.to_csv(D/'exact.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#98acbf','axes.titlecolor':'#18334f','text.color':'#203448','axes.labelcolor':'#344c5d','xtick.color':'#344c5d','ytick.color':'#344c5d'})
fig,ax=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1,1.22]})
for v in ax:
    v.tick_params(axis='both',length=0,pad=6)
    v.set_axisbelow(True)
    v.grid(axis='y',color='#e2e9ee')
p=ax[0]
p.plot(a.index,a.flat_score,c='#c55c29',lw=2.3,ls='--',marker='o',label='One prediction per study')
p.plot(a.index,a.selection,c='#12658d',lw=2.3,marker='o',label='Patient predictions')
p.set(title='Checkpoint score  ·  lower is better',ylim=(.64,.78),xlabel='Training step',xticks=a.index,yticks=np.arange(.64,.781,.02))
p.legend(loc='lower left',bbox_to_anchor=(0,1.02),frameon=False,fontsize=10,ncol=1)
p.title.set_position((.5,1.29))
p.set_title('Checkpoint score  ·  lower is better',y=1.26,fontsize=13,weight='bold')
p=ax[1]
x=np.arange(3)
for off,(key,col,label) in enumerate([('main','#12658d','One variable'),('pair','#c55c29','Pair'),('triple','#7764a1','Three-way')]):
    vals=[100*b.loc[(ot,key,0,3,'base'),'recovery'] for ot in types]
    xx=x+(off-1)*.243
    p.bar(xx,vals,width=.2,color=col,label=label)
    for j,y in enumerate(vals):
        p.text(xx[j],max(y,0)+1.7,('%0.1f'%y).replace('-0.0','0.0'),ha='center',fontsize=10)
p.axhline(0,color='#9aa8b6',lw=.8)
p.set(xticks=x,xticklabels=['Binary','Continuous','RMST'],ylim=(-4,101),yticks=np.arange(0,101,20),xlabel='Randomized studies with 2,048 context patients')
p.set_title('Effect variation recovered (%)',y=1.26,fontsize=13,weight='bold')
p.legend(loc='lower center',bbox_to_anchor=(.5,1.03),frameon=False,fontsize=10,ncol=3,columnspacing=1.2,handlelength=1.5)
fig.subplots_adjust(top=.74,bottom=.16,left=.06,right=.99,wspace=.18)
fig.savefig(D/'diagnostics.png',dpi=165,facecolor='white')
