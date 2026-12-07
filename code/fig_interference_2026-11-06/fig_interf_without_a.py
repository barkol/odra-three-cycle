#!/usr/bin/env python3
"""Interference figure (art-perm, 06.11.2026: schematic panel removed, it is now in the 3D Fig. 1): threshold and gap graphs, ring comparison and 3D certification bars."""
import numpy as np
from gle_fig import *
import gle_bars as g
d=np.load('data/fig_interf.npz'); o=np.load('data/fig_readout.npz',allow_pickle=False)
W,H=13.15,4.35; r=R(W,H); gy,gh=.85,3.0
# (b)
f=np.linspace(.02,np.pi-1e-3,500); b=np.abs(1+np.exp(1j*f))
np.savetxt('gle/f4b.dat',np.column_stack([f,np.minimum(256/27/b**4,1e4),np.minimum(256/27*.125/b**4,1e4)]),fmt='%.6g')
np.savetxt('gle/f4bm1.dat',np.column_stack([d['fc1'],np.ones(5)]),fmt='%.5g'); np.savetxt('gle/f4bm2.dat',np.column_stack([d['fc05'],np.ones(5)]),fmt='%.5g')
np.savetxt('gle/f4c.dat',np.column_stack([d['fi'],d['gi'],d['gl']]),fmt='%.5g')
PI=np.pi; xb,wb=0.85,2.75
r.o+=[f'amove {xb} {gy}','begin graph',f'  size {wb} {gh}','  fullsize',f'  xaxis min 0 max {PI:.6f} hei .235','  xnames "0" "\\pi/2" "\\pi"',f'  xplaces 0 {PI/2:.6f} {PI:.6f}','  xsubticks off','  yaxis log min 0.1 max 100 hei .235','  xtitle "\\varphi" hei .26 dist .08','  ytitle "\\tex{$|c|/\\varepsilon$}" hei .26 dist .08','  data "gle/f4b.dat" d1=c1,c2 d2=c1,c3','  data "gle/f4bm1.dat" d3=c1,c2','  data "gle/f4bm2.dat" d4=c1,c2',f'  d1 line color {BL} lwidth .03',f'  d2 line color {OR} lstyle 4 lwidth .03',f'  d3 marker wcircle msize .11 color {BL}',f'  d4 marker wsquare msize .11 color {OR}','end graph']
yb=lambda v:gy+(np.log10(v)+1)/3*gh; xB=lambda p:xb+p/PI*wb
r.l((xb,yb(1)),(xb+wb,yb(1)),.008,GY,2); r.t(xB(.2),yb(18),'(3,1)','lc',.235); r.t(xB(2.05),yb(.17),'4-cycle','cc',.235)
r.t(xB(1.0),yb(.55),'w=\\varepsilon','lc',.215,BL) ; r.t(xB(2.3),yb(30),'w=0.5\\varepsilon','rc',.215,OR); r.lit(xb,gy+gh+.07,'a')
# (c)
xc,wc=4.5,2.45
r.o+=[f'amove {xc} {gy}','begin graph',f'  size {wc} {gh}','  fullsize',f'  xaxis min 0 max {PI:.6f} hei .235','  xnames "0" "\\pi/2" "\\pi"',f'  xplaces 0 {PI/2:.6f} {PI:.6f}','  xsubticks off','  yaxis min 0 max 1.6 dticks 0.5 hei .235','  xtitle "\\varphi" hei .26 dist .08','  ytitle "min_{\\theta} gap / \\varepsilon" hei .26 dist .08','  data "gle/f4c.dat" d1=c1,c2 d2=c1,c3',f'  d1 line color black lwidth .03',f'  d2 line color {GR} lstyle 4 lwidth .03','end graph']
yc=lambda v:gy+v/1.6*gh; xC=lambda p:xc+p/PI*wc
r.t(xC(.15),yc(.72),'ideal','lc',.215); r.t(xC(.1),yc(1.43),"\\kappa'=40\\varepsilon",'lc',.215,GR); r.lit(xc,gy+gh+.07,'b')
# (d)
xd,wd=7.1,1.45
r.o+=['amove %.3f %.3f'%(xd,gy),f'box {wd} {gh}']
Xd=lambda v:xd+(v+.55)/2.1*wd
for v,t_ in ((0,'(3,1)'),(1,'(4)')):
    r.l((Xd(v),gy),(Xd(v),gy+.06)); r.t(Xd(v),gy-.08,t_,'tc',.215)
for v in (0,.5,1,1.5): r.l((xd,yc(v)),(xd+.06,yc(v)))
r.t(xd+wd/2,gy-.53,'type','cc',.26)
for dx,a,b,mf,mw in ((-.27,o['siec_i'],o['siec_k'],'fcircle','wcircle'),(.05,o['dr_i'],o['dr_k'],'fsquare','wsquare'),(.32,o['bez'],None,'ftriangle',None)):
    for i in (0,1):
        if b is not None: r.m(Xd(i+dx),yc(b[i]),mw,.16,GR)
        r.m(Xd(i+dx),yc(a[i]),mf,.13)
for k,(mk,t_) in enumerate((('fcircle','net'),('fsquare','lab'),('ftriangle','unl'))):
    y=yc(.5)-k*.25; r.m(xd+.2,y,mk,.13); r.t(xd+.33,y,t_,'lc',.2)
r.lit(xd,gy+gh+.07,'c')
# (e)
class Wsp(g.P):
    def __init__(s,*a,**k):
        g.P.__init__(s,1,1,*a,**k); s.o=r.o
p=Wsp(9.5,1.72,.32,.28,22,38,.62,.235,gc=(2,4),gr=(3,)); D=o['c']; p.siatka(D)
for q,t_ in enumerate(['0','1.0*','1.7','2.6','\\pi*']):
    x,y=p.p(0,q+.5); p.tekst(x-.1,y-.04,t_,'rc',.215)
for c,t_ in enumerate([26,32,26,32,26,32]):
    x,y=p.p(c+.5,5); p.tekst(x+.03,y-.12,str(t_),'tc',.19)
for a,b_,t_ in ((0,2,'none'),(2,4,'1%'),(4,6,'2%')):
    A_,B_=p.p(a+.08,5),p.p(b_-.08,5); e=.42; p.linia((A_[0],A_[1]-e),(B_[0],B_[1]-e)); x,y=p.p((a+b_)/2,5); p.tekst(x,y-e-.07,t_,'tc',.215)
A_=p.p(0,0); p.linia(A_,(A_[0],A_[1]+p.zh),.012)
for v in (50,100): p.tekst(A_[0]-.08,A_[1]+v/100*p.zh,str(v),'rc',.195)
p.tekst(8.45,4.05,"(d) network, \\kappa'=40\\varepsilon",'bl',.25)
r.koniec('fig_interference')
