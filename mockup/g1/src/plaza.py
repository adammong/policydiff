"""The repo's crowded plaza, walked by Unitree's RL Lab policy and by SONIC, with the same navigator and the same shoves."""
import sys,math,copy,numpy as np
from core import G
REPO=str(G.parents[1]);sys.path[:0]=[REPO,REPO+'/examples'];sys.dont_write_bytecode=True
import example_humanoid as X
from core import *
from planner import Planner,Walker,WALK,SLOW
W=ASSETS/'weights'
class SonicWalker:
    name='SONIC'
    def __init__(s): s.t=Sonic(W/'sonic',2);s.w=Walker(Planner(W/'sonic/planner_sonic.onnx',2));s.def_xml=DEFAULT.astype(np.float32)
    def prepare(s,m): fit_motors(m,SONIC)
    def reset(s,d,cmd): s.w.reset(None);s.t.reset(d.qpos[:36],s.w.Q[0]);s.face=np.array([1.,0.])
    def step(s,d,cmd,t):
        yaw=X.yaw_from_quat(d.qpos[3:7]);c,n=math.cos(yaw),math.sin(yaw);v=np.array([c*cmd[0]-n*cmd[1],n*cmd[0]+c*cmd[1]]);sp=float(np.hypot(*v))
        if sp<.08: s.w.command(0,-1,(0,0),tuple(s.face))
        else:
            a=yaw+float(cmd[2])*1.2;s.face=np.array([math.cos(a),math.sin(a)]);s.w.command(WALK if sp>.45 else SLOW,sp,tuple(v/sp),tuple(s.face))
        q=s.t(d.qpos[:36],d.qvel[:35],s.w.ref(),s.w.f);s.w.advance();return q
    def drive(s,m,d,q): d.ctrl[:29]=q
class LabWalker(X.RLLabPolicy):
    name='RL Lab'
    def __init__(s): super().__init__(W/'pd-assets')
    def prepare(s,m): pass
    def drive(s,m,d,q): d.ctrl[:]=np.clip((q-d.qpos[7:36])*s.kp-d.qvel[6:35]*s.kd,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
def shoves(kick,times=(3.,6.5,10.)): return [(t,kick*sg) for t,sg in zip(times,(1,-1,1))]
def walk(k,cls,kick,seconds=18.,log=3):
    sc=X.scenarios()[k];m,pn,pg,og=X.build_scene(MENAGERIE,sc);pol=cls();pol.prepare(m);d=mj.MjData(m);qa=[m.joint(n).qposadr[0] for n in pn];da=[m.joint(n).dofadr[0] for n in pn]
    env={m.geom(n).id for n in og}|{m.geom(n).id for n in pg};rob={i for i in range(m.ngeom) if 1<=m.geom_bodyid[i]<=30}
    d.qpos[:7]=[0,0,.793,1,0,0,0];d.qpos[7:36]=pol.def_xml;X.set_pedestrians(m,d,qa,da,sc,0.);mj.mj_forward(m,d);cmd=np.zeros(3,np.float32);pol.reset(d,cmd);todo=shoves(kick) if kick else [];rows=[];goal=sc['goal'];reached=None;hits=0;fell=None;touch=False
    for f in range(int(seconds*50)+1):
        t=f*.02;yaw=X.yaw_from_quat(d.qpos[3:7]);dist=float(np.linalg.norm(d.qpos[:2]-goal))
        if reached is None and dist<X.GOAL_RADIUS and d.qpos[2]>.5: reached=t
        if fell is None and d.qpos[2]<X.FALL_HEIGHT: fell=t
        cmd=np.zeros(3,np.float32) if reached is not None else .55*cmd+.45*X.navigate(d.qpos[:3],yaw,sc,t)
        if todo and t>=todo[0][0]: d.qvel[1]+=todo.pop(0)[1]
        q=pol.step(d,cmd,t)
        if f%log==0: rows.append(dict(t=t,qpos=d.qpos.copy(),qvel=d.qvel[:35].copy(),cmd=cmd.copy(),target=np.array(q),dist=dist,clear=X.min_crowd_clearance(d.qpos[:3],sc,t),touch=touch));hits+=touch;touch=False
        for i in range(10):
            X.set_pedestrians(m,d,qa,da,sc,t+i*.002);pol.drive(m,d,q);mj.mj_step(m,d)
            if not touch and d.ncon: g=d.contact.geom;touch=any((a in rob and b in env) or (b in rob and a in env) for a,b in g)
    return m,sc,rows,dict(reached=reached,fell=fell,hits=hits,end_height=round(float(d.qpos[2]),2),dist=round(dist,2),up=bool(d.qpos[2]>.6))
def job(a):
    k,c,v=a;return a,walk(k,{'lab':LabWalker,'sonic':SonicWalker}[c],v)[3]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as P: R=dict(P.map(job,[(k,c,v) for k in(0,1) for c in('lab','sonic') for v in(0,.75,1.,1.25,1.5,2.,2.5)],chunksize=1))
    for a,r in R.items(): print(a,r)
