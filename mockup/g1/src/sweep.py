import numpy as np,math,sys
from plaza import *
import plaza
def variant(face,gain,every,mode):
    class V(SonicWalker):
        def step(s,d,cmd,t):
            yaw=X.yaw_from_quat(d.qpos[3:7]);c,n=math.cos(yaw),math.sin(yaw);v=np.array([c*cmd[0]-n*cmd[1],n*cmd[0]+c*cmd[1]])*gain;sp=float(np.hypot(*v))
            s.k=getattr(s,'k',-1)+1
            if s.k%every==0 or sp<.08:
                if sp<.08:s.w.command(0,-1,(0,0),tuple(s.face))
                else:
                    a=yaw+float(cmd[2])*1.2 if face=='turn' else 0.
                    s.face=np.array([math.cos(a),math.sin(a)]);s.w.command(WALK if mode=='walk' or sp>.45 else SLOW,sp,tuple(v/sp),tuple(s.face))
            q=s.t(d.qpos[:36],d.qvel[:35],s.w.ref(),s.w.f);s.w.advance();return q
    return V
VAR=[('turn',1.,1,'mix'),('ahead',1.,1,'mix'),('ahead',1.25,1,'mix'),('ahead',1.25,1,'walk'),('ahead',1.,1,'walk'),('turn',1.25,1,'walk'),('ahead',1.5,1,'walk')]
def a_(x):
    if x[0]=='var': _,i,k,v=x;r=walk(k,variant(*VAR[i]),v)[3];return x,r
    _,c,v,ang=x;m=flat();cls={'lab':LabWalker,'sonic':SonicWalker}[c]
    # open floor: walk ahead at 0.6 m/s, one shove at 4 s, still up at 8 s?
    spec=mj.MjSpec.from_file(str(MENAGERIE/'scene.xml'))
    if c=='lab':
        for act in spec.actuators: act.gainprm=[1]+[0]*9;act.biasprm=[0]*10;act.ctrlrange=act.forcerange;act.ctrllimited=True
    m=spec.compile();m.opt.timestep=.002;pol=cls();pol.prepare(m);d=mj.MjData(m);d.qpos[:7]=[0,0,.793,1,0,0,0];d.qpos[7:36]=pol.def_xml;mj.mj_forward(m,d);cmd=np.zeros(3,np.float32);pol.reset(d,cmd)
    for f in range(400):
        cmd=.9*cmd+.1*np.array([.6,0,-.65*X.yaw_from_quat(d.qpos[3:7])],np.float32)
        if f==200+int(ang*10)%7*5: d.qvel[0]+=v*math.cos(ang);d.qvel[1]+=v*math.sin(ang)
        q=pol.step(d,cmd,f*.02)
        for _ in range(10): pol.drive(m,d,q);mj.mj_step(m,d)
    return x,bool(d.qpos[2]>.6)
if __name__=='__main__':
    from multiprocessing import Pool
    KS=(0,.5,1.);AN=[i*math.pi/6 for i in range(12)];VS=(.5,1.,1.5,2.,2.5,3.,3.5)
    J=[('var',i,k,v) for i in range(len(VAR)) for k in(0,1) for v in KS]+[('open',c,v,a) for c in('lab','sonic') for v in VS for a in AN]
    with Pool(5) as P: R=dict(P.map(a_,J,chunksize=1))
    for i,v in enumerate(VAR): print(v,[('goal' if (r:=R['var',i,k,q])['reached'] else 'fell' if r['fell'] else 'slow',r['hits']) for k in(0,1) for q in KS])
    for c in('lab','sonic'): print('open floor, still standing out of 12 directions',c,{v:sum(R['open',c,v,a] for a in AN) for v in VS})
