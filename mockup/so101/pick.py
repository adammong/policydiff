import json,sys
import numpy as np,mujoco
from multiprocessing import Pool
O,D=sys.argv[1:3];sys.path.insert(0,D);import env
ep=json.load(open(O+'/work/real.json'))[0];S,p=env.load(D);X=np.array(json.load(open(D+'/servo.json')))
def model(k,xy,fr=1.,kg=16.):
    s=env.build(O+'/work/so101',S['basket'][k],S['cube'][k],xy,fr)
    for g in s.geoms:
        if g.name=='cube' or (g.group==4 and g.name!='tablecontact'): g.condim=6;g.friction=[fr,.02,.002];g.solref=[.01,1]
    m=s.compile()
    for j in range(5):
        kp=np.exp(X[j]);m.actuator_gainprm[j,0]=kp;m.actuator_biasprm[j,1:3]=[-kp,0];m.dof_damping[j]=np.exp(X[5+j]);m.dof_frictionloss[j]=np.exp(X[10+j])
    m.actuator_gainprm[5,0]=kg;m.actuator_biasprm[5,1:3]=[-kg,0];m.dof_damping[5]=.5
    return m
def play(k,m):
    d=mujoco.MjData(m);J=env.Joints(m,p[7:12]);F=np.array([f[1:13] for f in ep['runs'][k]['frames']],float);C=np.array([J.rad(f[6:]) for f in F]);n=len(F);dt=ep['dt']
    d.qpos[:6]=J.rad(F[0,:6]);mujoco.mj_forward(m,d);out=[]
    for t in range(n):
        out.append(d.qpos.copy())
        while d.time+.001<(t+1)*dt: d.ctrl[:]=C[int(np.clip((d.time-X[15])/dt,0,n-1))];mujoco.mj_step(m,d)
    return np.array(out)
def inside(k,q):
    x,y,yaw,W,L,H=S['basket'][k];return bool(abs(q[0]-x)<W/2 and abs(q[1]-y)<L/2 and q[2]<.03)
def go(a):
    k,dx,dy,fr,kg=a;c=S['cube'][k];q=play(k,model(k,(c[0]+dx,c[1]+dy),fr,kg));z=q[:,8];return a,int((z>.05).sum()),inside(k,q[-1,6:9])
if __name__=='__main__':
    g=np.arange(-24,25,4)/1000
    A=[(k,a,b,fr,kg) for k in(0,1) for fr in(.6,1.,1.5) for kg in(8.,16.) for a in g for b in g]
    with Pool(8) as P: R=P.map(go,A,chunksize=16)
    for k in(0,1):
        for fr in(.6,1.,1.5):
            for kg in(8.,16.):
                q={r[0][1:3]:r for r in R if r[0][0]==k and r[0][3:]==(fr,kg)};ok=sorted((round(float(np.hypot(*a))*1000,1),round(a[0]*1000),round(a[1]*1000)) for a,r in q.items() if r[2]);print('trial',k,'friction',fr,'grip',kg,'basket',len(ok),'/',len(q),ok[:3],'lifted',sum(r[1]>30 for r in q.values()))
                if fr==1. and kg==16.:
                    for b in g[::-1]: print(f'{b*1000:5.0f}',' '.join('B' if q[a,b][2] else 'L' if q[a,b][1]>30 else '.' for a in g))
