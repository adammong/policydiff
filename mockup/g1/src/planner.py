"""SONIC's motion planner: turns a direction and speed into a walking reference, as in localmotion_kplanner.hpp."""
import time,numpy as np,onnxruntime as ort
from core import *
SLOW,WALK,RUN=1,2,3
class Planner:
    def __init__(s,path,threads=8):
        o=ort.SessionOptions();o.intra_op_num_threads=threads;s.s=ort.InferenceSession(str(path),o);s.took=[]
    def infer(s,ctx,mode,speed,move,face,seed=1234):
        t=time.time();n=lambda v:np.array([v[0],v[1],0],np.float32)[None]
        q,k=s.s.run(None,dict(context_mujoco_qpos=ctx[None].astype(np.float32),target_vel=np.array([speed],np.float32),mode=np.array([mode],np.int64),movement_direction=n(move),facing_direction=n(face),random_seed=np.array([seed],np.int64),height=np.array([-1],np.float32),has_specific_target=np.zeros((1,1),np.int64),specific_target_positions=np.zeros((1,4,3),np.float32),specific_target_headings=np.zeros((1,4),np.float32),allowed_pred_num_tokens=np.array([[1]*6+[0]*5],np.int64)))
        s.took.append(time.time()-t);q=q[0][:int(k[0])].astype(float);T=len(q);N=int(T/30*50);out=np.zeros((N,36))
        for f in range(N): out[f]=lerp(q,f*.6)
        v=np.diff(out[:,7:],axis=0)*50;return out,np.vstack([v,v[-1:]])
def lerp(q,x):
    a=min(int(x),len(q)-1);b=min(a+1,len(q)-1);w=x-int(x) if a==int(x) else 0;r=q[a]*(1-w)+q[b]*w;r[3:7]=slerp(q[a,3:7],q[b,3:7],w);return r
class Walker:
    """Keeps a rolling reference: replan every second or when the command changes, fading new plans in over eight frames."""
    def __init__(s,planner): s.p=planner
    def reset(s,origin):
        c=np.zeros((4,36));c[:,2]=.78874;c[:,3]=1;c[:,7:]=DEFAULT;s.Q,s.V=s.p.infer(c,0,-1,(0,0),(1,0));s.f=0;s.last=None;s.age=0
    def command(s,mode,speed,move,face):
        c=(mode,round(speed,2),*np.round(move,2),*np.round(face,2));s.age+=1
        if c==s.last and s.age<50:return
        if s.last is not None and c[0]==s.last[0] and s.age<10:return  # at most ten plans a second... every 0.2 s here
        s.last=c;s.age=0;g=s.f+2;ctx=np.stack([lerp(s.Q,g+n/30*50) for n in range(4)]);q,v=s.p.infer(ctx,mode,speed,move,face)
        n=g-s.f+len(q);Q=np.zeros((n,36));V=np.zeros((n,29))
        for i in range(n):
            o=min(i+s.f,len(s.Q)-1);k=min(max(i+s.f-g,0),len(q)-1);w=min(max((i-2)/8,0),1);Q[i]=s.Q[o]*(1-w)+q[k]*w;Q[i,3:7]=slerp(s.Q[o,3:7],q[k,3:7],w);V[i]=s.V[o]*(1-w)+v[k]*w
        s.Q,s.V,s.f=Q,V,0
    def ref(s): return s.Q,s.V
    def advance(s): s.f=min(s.f+1,len(s.Q)-1)
