"""Matched binary negative controls. Treatment is inert and only A confounds."""
from tasks import *
m=load()
start=time.time()
with open(D/'nulls.jsonl','w') as f:
    for seed in range(30,62):
        for obs in [0,1,-1]:
            x,t,y,_,oracle,emp=data(seed,2048,'binary','null',obs,3)
            a=x[:2048,0]
            crude=y[t==1].mean()-y[t==0].mean()
            strata=np.array([y[(a==i)&(t==1)].mean()-y[(a==i)&(t==0)].mean() for i in [0,1]])
            for v in ['base','hints'] if obs else ['base']:
                hints=np.array([[1,0],[0,0],[0,0]],np.float32) if v=='hints' else None
                mu,tau,prop,sd,idx=predict(m,x,t,y,None,'binary',hints)
                pred=mu[:,1]-mu[:,0]
                sheet(f,seed=seed,obs=obs,v=v,crude=crude,adjusted=strata.mean(),adjusted_gap=np.diff(strata).item(),pate=pred.mean(),gap=pred[64:].mean()-pred[:64].mean(),rmse=np.mean(pred**2)**.5,ard=tau.mean(),ard_gap=tau[64:].mean()-tau[:64].mean())
        if seed%4==1:print(seed,round(time.time()-start,2))
