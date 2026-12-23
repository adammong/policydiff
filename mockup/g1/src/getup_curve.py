"""How often each training checkpoint stands up, from every fall in the clip, starting flat on the floor."""
import numpy as np,json
from core import *
from multiprocessing import Pool
W=ASSETS/'weights/lab';C=clip(W/'fallAndGetUp1_subject1.npz');UPS=[(157,234),(490,598),(780,852),(1084,1177),(2005,2099),(2376,2491)]
def go(a):
    k,seed,u=a;A,B=UPS[u];m=flat();fit_motors(m,LAB);ref=C[A:B+40].copy();q=track(m,LabTracker(W/f'supermimic-explicit-{k}.pt'),ref,(B-A)/50+3.5,np.random.default_rng(seed) if seed else None);d=mj.MjData(m);low=[]
    for t in range(0,len(q),5):d.qpos[:]=q[t];mj.mj_kinematics(m,d);low.append(lowest(m,d))
    return a,bool((q[-50:,2]>.6).all()),low[0],min(low),float(q[-1,2])
if __name__=='__main__':
    K=('04min','05min','10min','15min','20min','final')
    with Pool(7) as P: R={r[0]:r[1:] for r in P.map(go,[(k,s,u) for k in K for s in range(5) for u in range(6)],chunksize=2)}
    print('start height range',min(r[1] for r in R.values()),max(r[1] for r in R.values()),'deepest visible point',round(min(r[2] for r in R.values()),3))
    for k in K: print(k,'exact start',[int(R[k,0,u][0]) for u in range(6)],'| varied starts',sum(R[k,s,u][0] for s in(1,2,3,4) for u in range(6)),'/ 24',[sum(R[k,s,u][0] for s in(1,2,3,4)) for u in range(6)])
