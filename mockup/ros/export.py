"""Real ROS 2 bags of GR00T N1.7 on a ROBOTIS AI Worker, beside a MuJoCo replay of the same commands.

    python export.py BAGS MENAGERIE OUT.json.gz
"""
import gzip,json,sys,pathlib
import numpy as np,mujoco as mj
HERE=pathlib.Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parents[1]),str(HERE.parents[1]/'examples')]
from policydiff import Run
from policydiff.adapters import ros2_mcap_topics
from policydiff.geometry import attach_model
from demo_meshes import shrink
RATE,LOG=100,5  # simulate on a 100 Hz command stream, keep every fifth sample
T='/leader/joint_trajectory_command_broadcaster_%s/joint_trajectory:positions'
def load(path): return ros2_mcap_topics(str(path),'Real robot',state=['/joint_states:position'],action=[T%'left',T%'right'],rate_hz=RATE)
def scene(menagerie):
    s=mj.MjSpec.from_file(str(menagerie/'robotis_ffw/ffw_sg2.xml'));s.worldbody.add_geom(name='floor',type=mj.mjtGeom.mjGEOM_PLANE,size=[0,0,.05]);return s.compile()
def main(bags,menagerie,out):
    m=scene(menagerie);q={m.joint(i).name:int(m.jnt_qposadr[i]) for i in range(m.njnt)};act={m.joint(m.actuator_trnid[i,0]).name:i for i in range(m.nu)};eps=[];model=None
    name=lambda n:n if n in q else n+'_joint';base=mj.MjData(m);mj.mj_forward(m,base);home=base.qpos.copy()
    for k,path in enumerate(sorted(bags.glob('**/*.mcap'))):
        run,dt=load(path);S,A=run.schema;F=np.array([f[1:-1] for f in run.frames],float);X,C=F[:,:len(S)],F[:,len(S):];info=json.loads((path.parent/'episode_info.json').read_text());assert all(name(n) in q for n in S),[n for n in S if name(n) not in q]
        def pose(x):
            z=home.copy()
            for n,v in zip(S,x):
                if 'wheel' in n: continue
                z[q[name(n)]]=v
                if n.startswith('gripper'):
                    for j,sign in((2,-1),(3,-1),(4,1)):  # the model's linkage: joints 2 and 3 turn the other way
                        if n[:-1]+str(j) in q: z[q[n[:-1]+str(j)]]=sign*v
            return z
        d=mj.MjData(m);d.qpos[:]=pose(X[0]);root=home[:7].copy();sim=[]
        for t in range(len(X)):
            sim.append(d.qpos.copy())
            for n,v in zip(S,X[t]):  # lift and head were not commanded in these topics, so they follow the recording
                if n in('lift_joint','head_joint1','head_joint2'): d.ctrl[act[n]]=v
            for n,v in zip(A,C[t]): d.ctrl[act[name(n)]]=v
            for _ in range(round(dt/m.opt.timestep)): mj.mj_step(m,d);d.qpos[:7]=root;d.qvel[:6]=0
        sim=np.array(sim);cols=[q[name(n)] for n in A];real=np.array([pose(x) for x in X]);err=np.degrees(np.abs(sim[:,cols]-real[:,cols]));cmderr=np.degrees(np.abs(C-real[:,cols]))
        def runof(label,source,Q):
            r=Run(label,source)
            for t in range(0,len(X),LOG): r.log({n:float(Q[t,q[name(n)]]) for n in A+['lift_joint','head_joint1','head_joint2']},{n:float(v) for n,v in zip(A,C[t])})
            attach_model(r,m,Q[::LOG],attribution='AI Worker model: ROBOTIS, Apache-2.0');shrink(r,max_faces=500,digits=3);return r
        a,b=runof('Real robot','Hardware',real),runof('MuJoCo','Simulation',sim);arms=[i for i,n in enumerate(A) if n.startswith('arm_r')];print(path.parent.parent.name,info['task_instruction'],round(len(X)*dt,1),'s | right arm mean',err[:,arms].mean().round(2),'deg, max',err[:,arms].max().round(1),'| real vs command',cmderr[:,arms].mean().round(2),'| worst',A[int(err.mean(0).argmax())],err.mean(0).max().round(2),flush=True)
        model=model or a.model;runs=[]
        for r in(a,b): o=r.data('Recorded');o.update(has_rewards=False,score=0,motion=dict(poses=r.motion['poses'],qpos=r.motion['qpos']));runs.append(o)
        eps.append(dict(format=1,task='ROBOTIS AI Worker, GR00T N1.7',seed=k,dt=dt*LOG,label=info['task_instruction'].strip().rstrip('.'),info=[f'{len(X)*dt:.0f} s, right arm {err[:,arms].mean():.1f}° apart on average',f'Gripper up to {err[:,A.index("gripper_r_joint1")].max():.0f}° apart'],signals=a.schema,model=model,runs=runs,view=dict(yaw=.55,tilt=.12,zoom=.5,pan=[.2,.32,.1])))
    z=gzip.compress(json.dumps(eps,separators=(',',':'),ensure_ascii=False).encode(),9,mtime=0);pathlib.Path(out).write_bytes(z);print(round(len(z)/1e6,2),'MB')
if __name__=='__main__': main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),sys.argv[3])
