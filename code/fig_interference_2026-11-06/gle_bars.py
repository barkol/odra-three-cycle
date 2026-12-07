#!/usr/bin/env python3
"""3D bar panels written as GLE commands from data/*.npz; GLE renders them (vector). Height: certified per cent; orange cap: false certificates;
hatched top: most trials rejected by chi^2; missing cell: not run."""
import numpy as np, math, subprocess, os
GLE=os.path.expanduser('~/bin/gle')
N=dict(t=(178,210,238),l=(46,84,140),r=(104,146,196)); O=dict(t=(240,170,40),l=(165,95,0),r=(205,130,10))
kol=lambda c:'rgb255(%d,%d,%d)'%c
class P:
    def __init__(s,w,h,x0,y0,cu,cv,a,b,zh,fs=.235,gc=(),gr=()): s.w,s.h,s.x0,s.y0,s.zh,s.fs=w,h,x0,y0,zh,fs; s.u=(cu*math.cos(math.radians(a)),cu*math.sin(math.radians(a))); s.v=(cv*math.cos(math.radians(b)),-cv*math.sin(math.radians(b))); s.gc,s.gr=gc,gr; s.o=[f'size {w} {h}','set font texcmr','set hei %.3f'%fs,'set lwidth 0.006','set cap round','set join round']
    def p(s,c,r,z=0):
        c=c+.5*sum(q<=c for q in s.gc); r=r+.5*sum(q<=r for q in s.gr)
        return s.x0+c*s.u[0]+r*s.v[0], s.y0+c*s.u[1]+r*s.v[1]+z/100*s.zh
    def wiel(s,pts,f):
        s.o+=[f'begin path stroke fill {kol(f)}','amove %.4f %.4f'%pts[0]]+['aline %.4f %.4f'%q for q in pts[1:]]+['closepath','end path']
    def linia(s,A,B,lw=.006,col='black'): s.o+=[f'set lwidth {lw}',f'set color {col}','amove %.4f %.4f'%A,'aline %.4f %.4f'%B,'set color black','set lwidth 0.006']
    def tekst(s,x,y,t,j='cc',hei=None):
        s.o+=['set just '+j,'set hei %.3f'%(hei or s.fs),'amove %.4f %.4f'%(x,y),'write "%s"'%t.replace('$','').replace(r'\rm ','').replace(r'{\rm loop}','{loop}')]
    def slup(s,c,r,z0,z1,kc,kresk=False,g=.84):
        d=(1-g)/2; c0,c1,r0,r1=c+d,c+1-d,r+d,r+1-d
        if z1>z0:
            s.wiel([s.p(c0,r0,z0),s.p(c0,r1,z0),s.p(c0,r1,z1),s.p(c0,r0,z1)],kc['l'])
            s.wiel([s.p(c0,r1,z0),s.p(c1,r1,z0),s.p(c1,r1,z1),s.p(c0,r1,z1)],kc['r'])
        if kc is O: s.o.append('set lwidth 0.022')
        s.wiel([s.p(c0,r0,z1),s.p(c0,r1,z1),s.p(c1,r1,z1),s.p(c1,r0,z1)],kc['t'])
        if kc is O: s.o.append('set lwidth 0.006')
        if kresk:
            for f in (.2,.4,.6,.8): s.linia(s.p(c0+f*(c1-c0),r0,z1),s.p(c0+f*(c1-c0),r1,z1),.012)
    def siatka(s,D):
        R,C=D.shape[:2]
        s.wiel([s.p(0,0),s.p(0,R),s.p(C,R),s.p(C,0)],(238,238,238))
        for c in range(C-1,-1,-1):
            for r in range(R):
                ok,zl,od,_=D[r,c]
                if np.isnan(ok): continue
                rej=od>=50
                if zl<.5: s.slup(c,r,0,ok,N,rej)
                else:
                    s.slup(c,r,0,ok,N); s.slup(c,r,ok,ok+zl,O)
    def osie(s,R,C,wiersze,kolumny,grupy,tyt,linie_r=(),linie_c=(),os_z=True):
        d=.13
        for r,t in enumerate(wiersze):
            x,y=s.p(0,r+.5); s.tekst(x-d,y-d*.35,t,'rc')
        for c,t in enumerate(kolumny):
            x,y=s.p(c+.5,R); s.tekst(x+d*.6,y-d*.75,str(t),'lc',s.fs*.92)
        for a,b,t in grupy:
            A=s.p(a+.08,R); B=s.p(b-.08,R); e=.46
            s.linia((A[0]+e*.75,A[1]-e),(B[0]+e*.75,B[1]-e)); x,y=s.p((a+b)/2,R); s.tekst(x+e*.75+.12,y-e-.17,t,'lc')
        if os_z:
            A=s.p(0,0); x=A[0]-.0
            s.linia((x,A[1]),(x,A[1]+s.zh),.012)
            for v in (0,50,100):
                y=A[1]+v/100*s.zh; s.linia((x-.05,y),(x,y),.012)
                if v: s.tekst(x-.09,y,str(v),'rc',s.fs*.9)
        ym=max(s.p(C,0,100)[1],s.p(0,0,100)[1]); s.tekst(.05,ym+.14,tyt,'bl',s.fs*1.03)
    def legenda(s,x,y,dy=.42):
        s.wiel([(x,y),(x+.3,y),(x+.3,y+.26),(x,y+.26)],N['t']); s.tekst(x+.42,y+.13,'certified','lc')
        y-=dy; s.wiel([(x,y),(x+.3,y),(x+.3,y+.26),(x,y+.26)],O['t']); s.tekst(x+.42,y+.13,'false certificates','lc')
        y-=dy; s.wiel([(x,y),(x+.3,y),(x+.3,y+.26),(x,y+.26)],N['t'])
        for f in (.25,.5,.75): s.linia((x+f*.3,y),(x+f*.3,y+.26),.012)
        s.tekst(x+.42,y+.13,'most rejected ($\\chi^2$)','lc')
    def zapisz(s,nazwa):
        s.o.append('')
        open(f'gle/{nazwa}.gle','w').write('\n'.join(s.o))
        r=subprocess.run([GLE,'-d','pdf','-o',f'{nazwa}.pdf',f'{nazwa}.gle'],cwd='gle',capture_output=True,text=True)
        subprocess.run(['pdfcrop','--margins','1',f'{nazwa}.pdf',f'{nazwa}_c.pdf'],cwd='gle',capture_output=True)
        if not os.path.exists(f'gle/{nazwa}_c.pdf') or 'nrecognised' in r.stdout+r.stderr or '>>' in r.stdout+r.stderr: raise SystemExit(r.stdout[-600:]+r.stderr[-300:])
if __name__=='__main__':
    d=np.load('data/fig_readout.npz',allow_pickle=False); si=np.load('data/fig_readout_si.npz',allow_pickle=False)
    # fig 2(d)
    p=P(20,14,1.75,1.75,.68,.62,20,30,.62,gc=(6,)); p.siatka(d['a']); p.osie(4,8,[r'$(3)$, $\delta=0$',r'$(4)$, $\delta=0$',r'$(2,1,1)$',r'$(2,2)$'],[14,17,20,26,30,40,26,40],[(0,6,'no error'),(6,8,'5%')],'(d) drift-matrix fit, SNR in dB'); p.zapisz('p2d')
    # fig 2(e)
    p=P(20,14,1.15,3.75,.38,.33,30,42,.62,.27,gr=(2,5)); p.siatka(d['b']); p.osie(9,4,[r'$(2,1)$',r'$(3)$',r'$(2,2)$',r'$(3,1)$',r'$(4)$',r'$(3,2)$',r'$(2,2,1)$',r'$(5)$',r'$(1^5)$'],[26,32,26,32],[(0,2,'none'),(2,4,'1%')],r"(e) rings, $\kappa'=20\varepsilon$"); p.legenda(.08,1.05,.36); p.zapisz('p2e')
    # fig 4(e)
    p=P(20,14,.72,1.75,.31,.26,20,38,.42,.255,gr=(3,)); p.siatka(d['c']); p.osie(5,6,[r'$0$',r'$1.0$*',r'$1.7$',r'$2.6$',r'$\pi$*'],[26,32,26,32,26,32],[(0,2,'none'),(2,4,'1%'),(4,6,'2%')],r"(e) $\kappa'=40\varepsilon$"); p.zapisz('p4e')
    # fig S3
    p=P(20,14,1.55,3.0,.40,.33,24,36,.6,.22,gr=(2,5)); ty=[str(t) for t in si['typy']]; g=[str(x) for x in si['g']]; wr=[('$(%s)$ %s'%(t.replace('+',','),q) if t!='1+1+1+1+1' else '$(1^5)$ %s'%q) for t,q in zip(ty,g)]
    p.siatka(si['D']); p.osie(9,8,wr,[26,32,40,26,32,'e1','e2','e5'],[(0,2,'none'),(2,3,r'$\sigma$'),(3,5,r'$e_1$'),(5,8,'kept')],r'(a) calibrated rings, type and $g_{loop}/\varepsilon$'); p.zapisz('pS3a')
    p=P(20,14,.75,3.1,.40,.42,16,32,.6,.22,gr=(3,)); p.siatka(si['C']); p.osie(5,10,[r'$0$',r'$1.0$',r'$1.7$',r'$2.6$',r'$\pi$'],[26,32]*5,[(0,2,'A'),(2,4,'B'),(4,6,'C'),(6,8,'D'),(8,10,'E')],r'(b) network, rows $\varphi$'); p.legenda(.1,1.0,.38); p.zapisz('pS3b')
    import csv
    with open('data/tab_readout.csv','w',newline='') as f:
        c=csv.writer(f); c.writerow('panel,row,column,certified_pct,false_pct,rejected_pct,trials'.split(','))
        for nm,D,rw,cl in (('ring_drift',d['a'],d['Ra'],d['Ca']),('ring_k20',d['b'],d['Rb'],d['Cb']),('network_k40',d['c'],['0','1.0','1.7','2.6','pi'],d['Cc'])):
            for i in range(D.shape[0]):
                for j in range(D.shape[1]): c.writerow([nm,rw[i],cl[j]]+[round(float(x),1) for x in D[i,j]])
    print('done')
