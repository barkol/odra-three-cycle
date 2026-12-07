import sys, json, collections, numpy as np
sys.path.insert(0,'/tmp/aachen-stage'); sys.argv=['x']
import aachen_mux as A
OUT='/tmp/aachen-stage/hw_run'; meta=json.load(open(f'{OUT}/meta.json'))
cnt={}
for j in (0,1):
    d=json.load(open(f'{OUT}/counts_job{j}.json'))
    for pi,kd in d.items(): cnt.setdefault(pi,{}).update(kd)
asg=meta['asg']
def patch_data(pi): return {str(n):{k:cnt[str(pi)][k][n] for k in A.KEYS} for n in range(19)}
def sig_acc(counts,i):
    t=sum(counts.values()); return sum(c for b,c in counts.items() if all(b[::-1][q]=='0' for q in range(5) if q!=i))/t
res={}
for name,kind,dt,rep in A.CONFIGS:
    pis=[pi for pi,(n,k,d,r,S) in enumerate(asg) if n==name]; want='3-cycle' if kind=='target' else 'identity'
    singles=[]; 
    for pi in pis:
        r=A.analyse_data(patch_data(pi),dt,500,pi); singles.append((pi,r['type'],r['perm'],round(r['boot'][want],3)))
    pooled=A.analyse_data(A.pool_counts([patch_data(pi) for pi in pis]),dt,1000,99)
    acc=np.mean([[sig_acc(patch_data(pi)['0'][f'{k}{i}X'],i) for k in range(3) for i in range(3)] for pi in pis])
    print(f"@@HW {name} dt={dt} replicas={len(pis)}: pooled {pooled['type']} {pooled['perm']} boot {{{', '.join(f'{a} {b:.3f}' for a,b in pooled['boot'].items())}}} | single {singles} | acc(phase0) {acc:.3f}",flush=True)
    res[name]=dict(dt=dt,pooled=pooled,single=singles)
json.dump(res,open(f'{OUT}/analysis.json','w'),default=str,indent=1)
