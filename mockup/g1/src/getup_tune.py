import numpy as np
from core import *
from multiprocessing import Pool
W=G/'weights/lab';C=clip(W/'fallAndGetUp1_subject1.npz');UPS=[(157,234),(490,598),(780,852),(1084,1177),(2005,2099),(2376,2491)]
def go(a):
    k,lead,fr,dt,seed,u=a;A,B=UPS[u];m=flat();fit_motors(m,LAB);m.opt.timestep=dt;m.geom_friction[:,0]=fr
    if k.startswith('walk'): ref=C[1240:1400];pol=LabTracker(W/f'{k[5:]}.pt')
    else: ref=C[A-lead:B+40];pol=LabTracker(W/f'{k}.pt')
    q=track(m,pol,ref,min(len(ref)/50+1.5,12),np.random.default_rng(seed) if seed else None);return a,bool((q[-50:,2]>.6).all())
if __name__=='__main__':
    m=flat();print('friction',m.geom_friction[:3,0],'armature after',LAB[0][:6].round(4))
    S='supermimic-explicit-final'
    J=[(S,l,f,.002,0,u) for l in(0,25,50) for f in(.6,1.,1.3) for u in range(6)]+[(S,0,1.,.001,0,u) for u in range(6)]+[(k,0,1.,.002,s,u) for k in('supermimic-explicit-04min','supermimic-explicit-05min','supermimic-explicit-10min','supermimic-explicit-15min','supermimic-explicit-20min',S) for s in(1,2,3,4) for u in range(6)]+[('walk '+k,0,1.,.002,0,0) for k in('ppo-explicit-final','ppo-explicit-05min',S,'supermimic-explicit-04min')]
    with Pool(7) as P: R=dict(P.map(go,J,chunksize=2))
    for l in(0,25,50):
        for f in(.6,1.,1.3): print('final lead',l,'friction',f,[int(R[S,l,f,.002,0,u]) for u in range(6)])
    print('dt .001',[int(R[S,0,1.,.001,0,u]) for u in range(6)])
    for k in('04min','05min','10min','15min','20min','final'): print(k,'of 4 noisy starts, per get-up',[sum(R['supermimic-explicit-'+k,0,1.,.002,s,u] for s in(1,2,3,4)) for u in range(6)])
    print({k[0]:v for k,v in R.items() if k[0].startswith('walk')})
