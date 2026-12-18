import os
import numpy as np,torch,sys,time,json,hashlib
from pathlib import Path
from oci.tabular_pfn.training import load_tabular_run
D=Path(__file__).resolve().parent
def load():
    torch.set_num_threads(1)
    model,state=load_tabular_run(Path(os.environ.get('PFN_AUDIT_RUN',D)),'cuda')
    print('loaded',state['step'],model.cfg.attention_precision)
    return model
def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device="cuda",dtype=torch.float32)
def recall(i,x):
    return len(set(x.tolist())&set(i))/max(len(i),1)
@torch.inference_mode()
def predict(m,x,t,y,event,ot,hints=None,rows=None,ablate=False):
    n=len(y)
    X=tensor(x)
    mask=torch.isnan(X).float()
    outputs,p,scale,mem=m(X[:n],tensor(t),tensor(y),X[n:],M_ctx=mask[:n],M_q=mask[n:],outcome_type=ot,event_ctx=tensor(event) if event is not None else None,role_hints=hints,**({"bootstrap_rows":rows} if rows is not None else {}))
    mu,sd=m.risk_stats(outputs,scale)
    tau=m._query_solver_stats(X[n:],mask[n:],mem)[10]
    if ot=="continuous":tau=tau*scale.grid_scale
    idx={k:getattr(mem,k).cpu().numpy() for k in ("cate_idx","nuis_idx","attn_idx","cate_pair_a","cate_pair_b") if getattr(mem,k) is not None}
    return mu.cpu().numpy().astype(float),tau.cpu().numpy(),p.sigmoid().cpu().numpy().ravel(),sd.cpu().numpy(),idx
def stats(true,pred):
    delta=pred-true
    t=true-true.mean();p=pred-pred.mean()
    return dict(mse=np.mean(delta**2),bias=delta.mean(),ate=true.mean(),pate=pred.mean(),het=np.mean(t*t),phet=np.mean(p*p),cov=np.mean(t*p),cmse=np.mean((t-p)**2),tv=np.mean(true**2),absdiff=np.mean(abs(delta)))
def sheet(f,**kwargs):
    f.write(json.dumps(kwargs,default=lambda v:v.item() if hasattr(v,"item") else str(v),allow_nan=False)+"\n")
    f.flush()
def data(seed,n,ot,law,obs,width=500):
    rng=np.random.default_rng(821560+seed)
    q=128
    base=rng.integers(0,2,(8192+q,3)).astype(float)
    base[-q:]=np.indices((2,2,2)).reshape(3,-1).T.repeat(q//8,axis=0)
    ix=np.r_[0:n,8192:8192+q]
    base=base[ix];a,b,c=(2*base-1).T
    u,v,w=rng.random((3,8192))[:,:n]
    t=(u<(.5+obs*.3*a[:n])).astype(float)
    z={"null":0*b,"constant":0*b+1,"shared":a,"main":b,"pair":b*c,"triple":a*b*c,"same_sign":.8+.65*b}[law]
    z*=(-1)**seed
    if ot=="binary":
        m=.38+.13*a
        d=.12*z
        y=(v<m[:n]+t*d[:n]).astype(float)
        event=None
    elif ot=="continuous":
        m=.6*a
        d=.6*z
        y=m[:n]+t*d[:n]+rng.normal(size=n)
        event=None
    else:
        rate=np.exp(.6*a)
        def mean(l):return -np.expm1(-l)/l
        m=mean(rate)
        d=mean(rate*np.exp(-.55*z))-m
        time=-np.log(v)/(rate[:n]*np.exp(-.55*z[:n]*t))
        if ot=='rmst':drop=np.ones(n)
        elif ot=='arm_censor':drop=np.minimum(1,-np.log(w)/np.where(t,.3,1.5))
        elif ot=='reverse_censor':drop=np.minimum(1,-np.log(w)/np.where(t,1.5,.3))
        event=(time<=drop).astype(float)
        y=np.minimum(time,drop)
    noise=np.random.default_rng(821900+seed).integers(0,2,(width-3,8192+q),dtype='int8')[:,ix].T
    x=np.column_stack((base,noise)).astype(np.float32)
    cell=base@np.array([4,2,1],int)
    empirical=np.array([[y[(cell[:n]==j)&(t==arm)].mean() for arm in [0,1]] for j in range(8)])
    return x,t,y,event,np.column_stack((m,m+d))[-q:],empirical[cell[n:].astype(int)]
def experiment(m,f,seed,n,ot,law,obs,ps,variants):
    x,t,y,event,oracle,emp=data(seed,n,ot,law,obs,max(ps))
    d=oracle[:,1]-oracle[:,0]
    results={}
    for p in ps:
        for v in variants:
            if v=="hints" and p<500: continue
            if v in ('swap','reverse_x') and p>3:continue
            if v=='perm' and p<500:continue
            if v=='hints' and law in ("constant","null"): continue
            xx=x[:,:p].copy()
            mods={"main":[1],"pair":[1,2],"triple":[0,1,2],"shared":[0],"same_sign":[1]}.get(law,[])
            hints=None
            if v=='hints':
                hints=np.zeros((p,2),np.float32);hints[0,0]=obs;hints[mods,1]=1
            if v=='reverse_x':xx=1-xx
            if v=='perm':xx=xx[:,::-1]
            mu,tau,prop,sd,idx=predict(m,xx,1-t if v=='swap' else t,y,event,ot if event is None else 'rmst',hints)
            if v=='swap':mu=mu[:,::-1];tau=-tau
            pred=mu[:,1]-mu[:,0]
            if v=='base':results[p]=pred
            ref=results[p] if v!='base' else results[min(ps)]
            combos=set(zip(idx.get('cate_pair_a',[]),idx.get('cate_pair_b',[])))
            sheet(f,seed=seed,n=n,ot=ot,law=law,obs=obs,p=p,v=v,**stats(d,pred),arm=np.mean((mu-oracle)**2),ard=stats(d,tau),cells=stats(d,emp[:,1]-emp[:,0]) if ot not in ('arm_censor','reverse_censor') else None, mae_change=np.mean(abs(pred-ref)),sq_change=np.mean((pred-ref)**2),max_change=np.max(abs(pred-ref)), flip=np.mean(pred*ref<0),mod=recall(mods,idx["cate_idx"]),att=recall(mods,idx["attn_idx"]),pair=int((1,2) in combos or (2,1) in combos),p0sd=sd[:,0].mean(),pred=pred.reshape(8,-1).mean(1).tolist(),truth=d.reshape(8,-1).mean(1).tolist())
