"""Shared Unitree G1 physics and the two tracker policies, following each project's own observation code."""
import os, re, numpy as np, mujoco as mj, onnxruntime as ort, torch
from pathlib import Path
G=Path(__file__).resolve().parents[1]
ASSETS=Path(os.environ.get('G1_ASSETS',G))  # holds code/ and weights/
MENAGERIE=ASSETS/'code/mujoco_menagerie/unitree_g1'
A5020,A14,A22,A4010=.003609725,.010177520,.025101925,.00425;W=10*2*3.1415926535
LEG=['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'];ARM=['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']
JOINTS=[f'{s}_{j}' for s in('left','right') for j in LEG]+['waist_yaw','waist_roll','waist_pitch']+[f'{s}_{j}' for s in('left','right') for j in ARM]
M2I=np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])  # isaac slot -> mujoco joint
I2M=np.argsort(M2I)
def short(j): return re.sub('^(left|right)_','',j)
def drive(hip_pitch):
    """armature, kp, kd, effort in MuJoCo joint order. hip_pitch picks the motor each project assumes there."""
    out=[]
    for j in JOINTS:
        s=short(j)
        a,n,e=(hip_pitch if s=='hip_pitch' else (A22,1,139.) if s in('hip_roll','knee') else (A14,1,88.) if s in('hip_yaw','waist_yaw') else (A5020,2,50.) if s in('ankle_pitch','ankle_roll','waist_roll','waist_pitch') else (A4010,1,5.) if s in('wrist_pitch','wrist_yaw') else (A5020,1,25.))
        out.append((a*n,a*n*W*W,4*a*n*W,e))
    return np.array(out).T
LAB=drive((A14,1,88.));SONIC=drive((A22,1,139.))
DEFAULT=np.array([{'hip_pitch':-.312,'knee':.669,'ankle_pitch':-.363,'elbow':.6,'shoulder_pitch':.2,'shoulder_roll':.2 if j.startswith('left') else -.2}.get(short(j),0.) for j in JOINTS])
def fit_motors(m,d):
    """Position servos with the training gains. The robot's joints are dofs 6..35 and actuators follow JOINTS."""
    arm,kp,kd,eff=d
    for i,j in enumerate(JOINTS): assert j in m.joint(m.actuator_trnid[i,0]).name,(i,j)
    m.dof_armature[6:35]=arm;m.dof_frictionloss[6:35]=0;m.dof_damping[6:35]=0
    m.actuator_gaintype[:29]=mj.mjtGain.mjGAIN_FIXED;m.actuator_biastype[:29]=mj.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:29]=0;m.actuator_gainprm[:29,0]=kp;m.actuator_biasprm[:29]=0;m.actuator_biasprm[:29,1]=-kp;m.actuator_biasprm[:29,2]=-kd
    m.actuator_ctrllimited[:29]=0;m.actuator_forcelimited[:29]=1;m.actuator_forcerange[:29]=np.stack([-eff,eff],1);m.jnt_actfrclimited[:]=0
    m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
def mat(q):
    w,x,y,z=np.moveaxis(np.asarray(q,float)/np.linalg.norm(q,axis=-1,keepdims=True),-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).reshape(*np.shape(q)[:-1],3,3)
def qmul(a,b):
    w,x,y,z=a;W_,X,Y,Z=b;return np.array([w*W_-x*X-y*Y-z*Z,w*X+x*W_+y*Z-z*Y,w*Y-x*Z+y*W_+z*X,w*Z+x*Y-y*X+z*W_])
conj=lambda q:np.array([q[0],-q[1],-q[2],-q[3]])
def headq(q): h=np.array([q[0],0,0,q[3]]);return h/max(np.linalg.norm(h),1e-9)
def slerp(a,b,t):
    a,b=np.asarray(a,float),np.asarray(b,float);d=a@b
    if d<0:b,d=-b,-d
    if d>.9995:q=a+(b-a)*t
    else:o=np.arccos(d);q=(np.sin((1-t)*o)*a+np.sin(t*o)*b)/np.sin(o)
    return q/np.linalg.norm(q)
def velocities(qpos,dt=.02):
    """Central differences: world linear and angular velocity of the pelvis, then joints."""
    n=len(qpos);v=np.zeros((n,6+qpos.shape[1]-7));m0=np.maximum(np.arange(n)-1,0);p1=np.minimum(np.arange(n)+1,n-1);h=((p1-m0)*dt)[:,None]
    v[:,:3]=(qpos[p1,:3]-qpos[m0,:3])/h;v[:,6:]=(qpos[p1,7:]-qpos[m0,7:])/h
    for i in range(n):
        q=qmul(qpos[p1[i],3:7],conj(qpos[m0[i],3:7]));q=q if q[0]>=0 else -q;s=np.linalg.norm(q[1:]);v[i,3:6]=(q[1:]/s*2*np.arctan2(s,q[0]) if s>1e-9 else 0)/h[i]
    return v
class LabTracker:
    """ImitationLab explicit tracker: ten frames of history plus the next ten reference frames."""
    drive=LAB
    def __init__(s,path):
        d=torch.load(path,map_location='cpu',weights_only=True)['policy_state_dict'];g=lambda k:d[k].double().numpy();s.ppo='module.0.module.base.running_mean' in d
        if s.ppo: b='module.0.module.base.';s.mu,s.sd=g(b+'running_mean'),np.sqrt(g(b+'running_var')+1e-5);s.L=[(g(f'{b}module.{i}.weight'),g(f'{b}module.{i}.bias')) for i in(0,2,4,6)]
        else: b='module.actor.';s.mu,s.sd=g(b+'obs_norm.mean'),np.sqrt(g(b+'obs_norm.var'))+1e-6;s.L=[(g(f'{b}net.{i}.weight'),g(f'{b}net.{i}.bias')) for i in(0,2,4,6,8)]
        s.kp=s.drive[1];s.scale=.25*s.drive[3]/s.drive[1]
    def net(s,x):
        x=(x-s.mu)/s.sd
        if s.ppo:x=np.clip(x,-s.clip,s.clip) if getattr(s,'clip',None) else x
        for i,(w,b) in enumerate(s.L):
            x=w@x+b
            if i<len(s.L)-1:x=np.where(x>0,x,np.expm1(np.minimum(x,0)))
        return x
    def reset(s,ref):  # ref: qpos [T,36] at 50 Hz
        s.ref=ref;s.v=velocities(ref);s.R=mat(ref[:,3:7]);s.act=np.zeros(29);s.h=None
    def goal(s,f):
        T=len(s.ref);c=min(f,T-1);R0=s.R[c];n=np.sqrt(R0[0,0]**2+R0[1,0]**2+1e-9);co,si=R0[0,0]/n,R0[1,0]/n;Ht=np.array([[co,si,0],[-si,co,0],[0,0,1]]);out=[]
        for k in range(f+1,f+11):
            i=min(k,T-1);ok=k<=T-1;R=s.R[i]
            out+=[Ht@(s.ref[i,:3]-s.ref[c,:3]),(Ht@R)[:,:2].ravel(),R.T@s.v[i,:3]*ok,R.T@s.v[i,3:6]*ok,s.ref[i,7:][M2I],s.v[i,6:][M2I]*.1*ok]
        return np.concatenate(out)
    def __call__(s,qpos,qvel,f):
        R=mat(qpos[3:7]);ref=s.R[min(f,len(s.ref)-1)]
        o=np.concatenate([(qpos[7:36]-DEFAULT)[M2I],qvel[6:35][M2I],qvel[3:6],-R[2],s.act,(R.T@ref)[:,:2].ravel()])
        s.h=[o]*10 if s.h is None else s.h[1:]+[o]
        s.act=np.clip(s.net(np.concatenate(s.h+[s.goal(f)])),-20,20);return DEFAULT+s.scale*s.act[I2M]
class Sonic:
    """GEAR-SONIC tracker: an encoder turns the reference into 64 tokens, a decoder turns tokens and history into motor targets."""
    drive=SONIC
    def __init__(s,folder,threads=4):
        o=ort.SessionOptions();o.intra_op_num_threads=threads;s.enc,s.dec=[ort.InferenceSession(str(Path(folder)/f'model_{k}coder.onnx'),o) for k in('en','de')];s.scale=.25*s.drive[3]/s.drive[1]
    def reset(s,qpos,ref0):
        s.act=np.zeros(29);s.h=None;s.turn=qmul(headq(qpos[3:7]),conj(headq(ref0[3:7])))
    def __call__(s,qpos,qvel,ref,f):  # ref: (qpos [T,36], joint velocity [T,29]) at 50 Hz
        Q,V=ref;R=mat(qpos[3:7]);i=np.minimum(f+np.arange(10)*5,len(Q)-1);e=np.zeros(1762,np.float32);e[4:294]=Q[i][:,7:][:,M2I].ravel();e[294:584]=V[i][:,M2I].ravel()
        e[601:661]=np.concatenate([(mat(qmul(conj(qpos[3:7]),qmul(s.turn,Q[k,3:7]))))[:,:2].ravel() for k in i])
        tok=s.enc.run(None,{'obs_dict':e[None]})[0][0];now=(qvel[3:6].copy(),(qpos[7:36]-DEFAULT)[M2I],qvel[6:35][M2I].copy(),s.act.copy(),-R[2])
        s.h=[now]*10 if s.h is None else s.h[1:]+[now]
        x=np.concatenate([tok]+[np.concatenate([h[k] for h in s.h]) for k in range(5)]).astype(np.float32);s.act=s.dec.run(None,{'obs_dict':x[None]})[0][0].astype(float)
        return DEFAULT+s.scale*s.act[I2M]
def clip(path):
    z=np.load(path,allow_pickle=False);return np.concatenate([z['body_pos_w'][:,0],z['body_quat_w'][:,0],z['joint_pos']],1).astype(float)
def flat():
    """Bare floor and the G1 with capsule hands, shins and feet, so every visible part can touch the ground."""
    s=mj.MjSpec.from_file(str(MENAGERIE/'g1_mjlab.xml'));s.worldbody.add_geom(name='floor',type=mj.mjtGeom.mjGEOM_PLANE,size=[0,0,.05],contype=1,conaffinity=1,condim=3,friction=[1,.005,.0001])
    for b in s.bodies:
        for g in b.geoms:
            if g.name!='floor' and (g.contype or g.conaffinity): g.contype=1;g.conaffinity=1
    for j in JOINTS:
        n=next(x.name for x in s.joints if x.name.startswith(j));s.add_actuator(name=n,target=n,trntype=mj.mjtTrn.mjTRN_JOINT)
    m=s.compile();m.opt.timestep=.002;return m
def lowest(m,d):
    """Height of the lowest visible point of the robot."""
    z=1e9
    for i in range(m.ngeom):
        if m.geom_bodyid[i]>0 and m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH and not m.geom_contype[i]:
            k=m.geom_dataid[i];v=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]];z=min(z,(v@d.geom_xmat[i].reshape(3,3)[2]).min()+d.geom_xpos[i,2])
    return float(z)
def start(m,q):
    """Put the robot in a reference pose with its lowest visible point resting on the floor."""
    d=mj.MjData(m);d.qpos[:36]=q;mj.mj_forward(m,d);d.qpos[2]-=lowest(m,d);mj.mj_forward(m,d);return d
def track(m,pol,ref,seconds,noise=None):
    q0=ref[0].copy()
    if noise is not None:q0[7:]+=noise.normal(size=29)*.03
    d=start(m,q0);v=velocities(ref);d.qvel[:3]=v[0,:3];d.qvel[3:6]=mat(ref[0,3:7]).T@v[0,3:6];d.qvel[6:35]=v[0,6:]
    pol.reset(ref);out=[]
    for f in range(int(seconds*50)):
        out.append(d.qpos.copy());d.ctrl[:29]=pol(d.qpos,d.qvel,f)
        for _ in range(10): mj.mj_step(m,d)
    return np.array(out)
