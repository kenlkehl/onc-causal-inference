"""Independent 2,048-context stress tests, complement paired treatment recoding."""
from tasks import *
m=load()
part=int(sys.argv[1])
start=time.time()
with open(D/('panels%d.jsonl'%part),'w') as f:
    for seed in range(12):
        n=2048
        if part==0:
            for law in ['main','pair','triple','same_sign','null','shared','constant']:
                for obs in [0,1] if law in ('main','null','pair') else [0]:
                    vs=['base']
                    if law in ('main','pair','triple'):vs+=['hints']
                    if law in ('main','null','same_sign'):vs+=['swap']
                    if law=='main' and obs==0:vs+=['perm','reverse_x']
                    experiment(m,f,seed,n,'binary',law,obs,[3,500],vs)
        else:
            for ot in ['continuous','rmst','arm_censor','reverse_censor']:
                for law in ['main','null','pair','triple'] if ot in ['continuous','rmst'] else ['main','null']:
                    for obs in [0,1] if law=='main' and ot in ('continuous','rmst') else [0]:
                        ps=[3,500] if ot in ('continuous','rmst') else [3]
                        vs=['base','swap','hints'] if ot in ('continuous','rmst') and law=='main' else ['base']
                        experiment(m,f,seed,n,ot,law,obs,ps,vs)
        print(seed,n,round(time.time()-start,1))
