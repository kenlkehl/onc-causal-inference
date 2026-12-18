"""Exact null with equal observed risks by arm within each of 8 cells.
All N are divisible by 320. Every cell has observations under both arms."""
from tasks import *
m=load()
start=time.time()
original=m._query_attention
def track(*args,**kwargs):
    global saved_attn
    att,prop=original(*args,**kwargs)
    saved_attn=att
    return att,prop
m._query_attention=track
@torch.inference_mode()
def inspect(x,t,y):
    n=len(t)
    X=tensor(x)
    mask=torch.zeros_like(X)
    out,logits,scale,mem=m(X[:n],tensor(t),tensor(y),X[n:],M_ctx=mask[:n],M_q=mask[n:],outcome_type="binary")
    raw=m._query_solver_stats(X[n:],mask[n:],mem)
    mu,sd=m.risk_stats(out,scale)
    partial,_=m.risk_stats(out-m.attn_residual_scale.float()*saved_attn,scale)
    return [v.cpu().numpy() for v in (mu,raw[10],logits.sigmoid().flatten(),partial[:,1]-partial[:,0],raw[6]-raw[5])]
with open(D/'exact.jsonl','w') as f:
 for n in [960,2240,8000]:
    cells=np.indices((2,2,2)).reshape(3,-1).T
    x=cells.repeat(n//8,axis=0)
    test=cells.repeat(16,axis=0)
    for obs in [1,-1,0]:
        t=[];y=[]
        for a,b,c in cells:
            for arm in [0,1]:
                k=round((n//8)*(.5+obs*.3*(2*a-1)*(2*arm-1)))
                events=k*(1+a)//4
                assert events/k==.25+.25*a
                t.extend([arm]*k)
                y.extend([1]*events+[0]*(k-events))
        order=np.random.default_rng(18700+n).permutation(n)
        t=np.array(t)[order].astype(float)
        y=np.array(y)[order].astype(float)
        xx=np.vstack([x[order],test]).astype(float)
        for p in [3,1]:
            mu,tau,prop,partial,raw=inspect(xx[:,:p],t,y)
            pred=mu[:,1]-mu[:,0]
            sheet(f,n=n,p=p,obs=obs,crude=y[t==1].mean()-y[t==0].mean(),pate=pred.mean(),low=pred[:64].mean(),high=pred[64:].mean(),ard=tau.mean(),hist=partial.mean(),raw=raw.mean(),p0=mu[:,0].mean(),p1=mu[:,1].mean(),prop_low=prop[:64].mean(),prop_high=prop[64:].mean())
        print(n,obs,round(time.time()-start,1))
