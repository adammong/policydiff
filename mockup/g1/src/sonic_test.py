import numpy as np,time
from core import *
from planner import *
W=G/'weights';C=clip(W/'lab/fallAndGetUp1_subject1.npz');m=flat();fit_motors(m,SONIC);pol=Sonic(W/'sonic')
def run(ref,T):
    d=start(m,ref[0]);V=velocities(ref)[:,6:];d.qvel[6:35]=V[0];pol.reset(d.qpos,ref[0]);z=[]
    for f in range(int(T*50)):
        z.append(d.qpos[:3].copy());d.ctrl[:29]=pol(d.qpos,d.qvel,(ref,V),f)
        for _ in range(10):mj.mj_step(m,d)
    return np.array(z)
z=run(C[1240:1400],5);print('tracks standing/walking clip: height',z[::25,2].round(2).tolist())
print('get-ups end height',[round(float(run(C[a:b+40],(b-a)/50+3)[-50:,2].mean()),2) for a,b in((157,234),(490,598),(780,852),(1084,1177),(2005,2099),(2376,2491))])
pl=Planner(W/'sonic/planner_sonic.onnx');w=Walker(pl)
for mode,sp in((SLOW,-1),(WALK,-1),(WALK,.7),(RUN,-1)):
    d=mj.MjData(m);d.qpos[:7]=[0,0,.79,1,0,0,0];d.qpos[7:36]=DEFAULT;w.reset(None);pol.reset(d.qpos,w.Q[0]);z=[]
    for f in range(400):
        if f>=50:w.command(mode,sp,(1,0),(1,0))
        z.append(d.qpos[:3].copy());d.ctrl[:29]=pol(d.qpos,d.qvel,w.ref(),w.f);w.advance()
        for _ in range(10):mj.mj_step(m,d)
    z=np.array(z);print('mode',mode,'speed',sp,'went',z[-1].round(2),'min height',z[:,2].min().round(2),'m/s',round((z[-1,0]-z[150,0])/5,2),'ref ended',w.Q[w.f,:2].round(2),'plan s',round(np.mean(pl.took),2))
