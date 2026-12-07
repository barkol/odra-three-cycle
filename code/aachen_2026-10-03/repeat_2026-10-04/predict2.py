import sys, pickle, json, numpy as np, collections
sys.path.insert(0,'/tmp/aachen-stage'); sys.argv=['x']
import aachen_mux2 as A
d=pickle.load(open('/tmp/aachen-stage/plan_sim2.pkl','rb')); sim=d['sim']
SH=int(sys.argv[1]) if len(sys.argv)>1 else 300
SH=180
out={}
for name,kind,dt,rep in A.CONFIGS:
    keys=[(name,r) for r in range(rep) if (name,r) in sim]
    if not keys: continue
    want='3-cycle' if kind=='target' else 'identity'
    pooled=[];single=[]
    for v in range(10):
        rng=np.random.default_rng(100+v)
        vs=[A.virtual_experiment(sim[k],SH,rng) for k in keys]
        r=A.analyse_data(A.pool_counts(vs),dt,300,v); pooled.append((r['type'],r['boot'][want]))
        for i,x in enumerate(vs):
            q=A.analyse_data(x,dt,150,v*10+i); single.append((q['type'],q['boot'][want]))
    ok=np.mean([t==want for t,_ in pooled]); okb=np.mean([t==want and b>=0.95 for t,b in pooled]); oks=np.mean([t==want for t,_ in single])
    out[name]=dict(kind=kind,dt=dt,replicas=len(keys),shots=SH,P_pooled_point_correct=ok,P_pooled_correct_and_boot_ge_095=okb,P_single_patch_point_correct=oks,mean_boot_pooled=float(np.mean([b for _,b in pooled])))
    print("@@PRED",name,dt,len(keys),"pooled correct %.1f, +boot>=.95 %.1f, single-patch correct %.2f, mean pooled boot %.2f"%(ok,okb,oks,np.mean([b for _,b in pooled])),flush=True)
json.dump(out,open('/tmp/aachen-stage/prediction2_S180.json','w'),indent=1)
