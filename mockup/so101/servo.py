"""Fit servo stiffness, damping, friction and command delay so the simulated arm tracks like the real one."""
import json,sys
import numpy as np,mujoco
from multiprocessing import Pool
O,D=sys.argv[1:3];sys.path.insert(0,D);import env
ep=json.load(open(O+'/work/real.json'))[0];S,p=env.load(D)
far=(.45,-.1)
M=[env.build(O+'/work/so101',S['basket'][k],S['cube'][k],far).compile() for k in(0,1)]
J=env.Joints(M[0],p[7:12]);F=[np.array([f[1:13] for f in ep['runs'][k]['frames']],float) for k in(0,1)]
Q=[np.array([J.rad(f[:6]) for f in f_]) for f_ in F];C=[np.array([J.rad(f[6:]) for f in f_]) for f_ in F]
def setp(m,x):  # x: per-joint log kp(5), log damping(5), log friction(5), delay s
    for j in range(5):
        kp=np.exp(x[j]);m.actuator_gainprm[j,0]=kp;m.actuator_biasprm[j,1]=-kp;m.dof_damping[j]=np.exp(x[5+j]);m.dof_frictionloss[j]=np.exp(x[10+j]);m.actuator_biasprm[j,2]=0
def sim(k,x,site=False):
    m=M[k];d=mujoco.MjData(m)
    if x is not None: setp(m,x)
    lag=0 if x is None else x[15];d.qpos[:6]=Q[k][0];mujoco.mj_forward(m,d);out=[];tip=[];dt=ep['dt'];n=len(C[k])
    for t in range(n):
        out.append(d.qpos[:6].copy());tip.append(d.site('gripperframe').xpos.copy())
        while d.time+.001<(t+1)*dt:
            d.ctrl[:]=C[k][int(np.clip((d.time-lag)/dt,0,n-1))];mujoco.mj_step(m,d)
    return(np.array(out),np.array(tip))
def cost(x):
    if not 0<=x[15]<=.2 or np.any(x[:5]>7.2) or np.any(x[:5]<1.5): return 9.
    return float(np.mean([np.sqrt(((sim(k,x)[0]-Q[k])[:,:5]**2).mean(0)).sum() for k in(0,1)]))
def tips(k,q):
    m=M[k];d=mujoco.MjData(m);r=[]
    for a in q: d.qpos[:6]=a;mujoco.mj_kinematics(m,d);r.append(d.site('gripperframe').xpos.copy())
    return np.array(r)
def report(x,n):
    for k in(0,1):
        q,t=sim(k,x);r=tips(k,Q[k]);e=np.linalg.norm(t-r,axis=1);g=[176,258][k];print(n,'trial',k,'joint rms deg',np.round(np.degrees(np.sqrt(((q-Q[k])**2).mean(0))),2),'tip error mm mean',round(e.mean()*1000,1),'max',round(e.max()*1000,1),'at grasp',np.round((t-r)[g]*1000,1))
if __name__=='__main__':
    report(None,'before')
    x=np.concatenate([np.log([60.]*5),np.log([1.]*5),np.log([.05]*5),[.06]]);sd=np.concatenate([[.8]*5,[.7]*5,[.8]*5,[.03]]);rng=np.random.default_rng(1);sg=1.;C_=np.ones(16);best=(cost(x),x)
    with Pool(8) as P:
        for it in range(90):
            Y=rng.normal(size=(32,16))*np.sqrt(C_);f=np.array(P.map(cost,[x+sg*sd*y for y in Y]));o=np.argsort(f)[:10];w=np.log(10.5)-np.log(np.arange(1,11));w/=w.sum()
            if f[o[0]]<best[0]: best=(f[o[0]],x+sg*sd*Y[o[0]])
            x=x+sg*sd*(w@Y[o]);C_=.8*C_+.2*(w@Y[o]**2);sg*=.985
            if it%30==29: print(it,round(best[0],4),flush=True)
    x=best[1];report(x,'after');print('kp',np.round(np.exp(x[:5]),1),'damping',np.round(np.exp(x[5:10]),2),'friction',np.round(np.exp(x[10:15]),3),'delay',round(x[15],3));json.dump(x.tolist(),open(D+'/servo.json','w'))
