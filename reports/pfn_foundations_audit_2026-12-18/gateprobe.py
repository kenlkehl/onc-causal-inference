"""Local forward hook on the diagnostic model only. Never change any weights."""
from tasks import *
m=load()
def run():
 start=time.time()
 with open(D/'gates.jsonl','w') as f, torch.inference_mode():
    for seed in range(12):
     for ot in ['binary','continuous','rmst']:
      for law in ['pair','null','main']:
        x,t,y,event,oracle,emp=data(seed,2048,ot,law,0,3)
        d=oracle[:,1]-oracle[:,0]
        for v in (['base','open','explicit'] if law=='pair' else ['base','open']):
            xx=x.copy()
            if v=='explicit':xx[:,2]=(x[:,1]==x[:,2]).astype(float)
            rec={}
            def hook(mod,inputs,out):
                rec["log"]=out.flatten()
                rec["z"]=inputs[0][:,-4]*5
                if v=='open':return torch.zeros_like(out)
            h=m.cate_pair_gate_head.register_forward_hook(hook)
            try:
                mu,tau,prop,sd,idx=predict(m,xx,t,y,event,ot)
            finally:h.remove()
            i=np.flatnonzero((idx["cate_pair_a"]+idx["cate_pair_b"])==3).item()
            pred=mu[:,1]-mu[:,0]
            sheet(f,seed=seed,ot=ot,law=law,v=v,**stats(d,pred),ard=stats(d,tau),gate=float(rec['log'][i].sigmoid().clamp(.001,1)),z=float(rec['z'][i]))
     print(seed,round(time.time()-start,1))
if __name__=='__main__':run()
