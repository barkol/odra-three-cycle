import os, sys, json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); os.environ['SPARK_BACKEND']='clean'
import run_spark_v5 as R, networkx as nx
from qiskit import transpile
from qiskit.transpiler import CouplingMap
cal=json.load(open(os.path.join(HERE,'..','data','aachen_cal.json')))
G=nx.Graph()
for k,v in cal['e2'].items():
    a,b=map(int,k.split('-'))
    if v['err']<0.02: G.add_edge(a,b)
def phys_of_logical(kind,dt,S):
    idx={p:i for i,p in enumerate(S)}; edges=[(a,b) for a,b in G.subgraph(S).edges]
    cm=CouplingMap([(idx[a],idx[b]) for a,b in edges]+[(idx[b],idx[a]) for a,b in edges])
    c=R.tomo_circuits(kind,dt)['00X']
    tc=transpile(c,coupling_map=cm,basis_gates=['rz','sx','x','cz','reset','measure'],optimization_level=3,seed_transpiler=20261003)
    lay=tc.layout.final_index_layout() if tc.layout else None
    # the measured physical qubit of each clbit: find measure ops
    m={}
    for ins in tc.data:
        if ins.operation.name=='measure': m[tc.find_bit(ins.clbits[0]).index]=S[tc.find_bit(ins.qubits[0]).index]
    return m
run1=json.load(open(os.path.join(HERE,'..','data','aachen_meta.json')))['asg']; run2=json.load(open(os.path.join(HERE,'..','data2','meta.json')))['asg']
for tag,asg,pi in (('run1',run1,8),('run1',run1,12),('run2',run2,10)):
    n,k,dt,r,S=asg[pi]; kind='target' if k=='target' else 'control'
    m=phys_of_logical(kind,dt,S); print(tag,'patch',pi,n,'dt',dt,'qubits',S,'clbit->physical',m)
