"""Record both G1 examples as PolicyDiff files."""
import json,gzip,math,sys,numpy as np
import plaza
from plaza import *
from demo_meshes import shrink
from policydiff import Run
from policydiff.geometry import attach_model
OUT=G.parent/'app/data'
def pack(name,eps):
    raw=json.dumps(eps,separators=(',',':'),ensure_ascii=False).encode();z=gzip.compress(raw,9,mtime=0);(OUT/f'{name}.json.gz').write_bytes(z);print(name,round(len(z)/1e6,2),'MB')
def finish(m,run,poses,attribution,outcome):
    shrink(attach_model(run,m,poses,action_unit='rad',attribution=attribution),max_faces=700,digits=3);o=run.data(outcome);o.pop('source',None);o['source']='MuJoCo';mo=run.motion
    o['motion']=dict(poses=mo['poses'],qpos=np.round(np.array(poses)[:,:36],4).tolist());return o
def episode(task,seed,label,dt,m,A,B,extra=None): return dict(format=1,task=task,seed=seed,label=label,dt=dt,signals=A[0].schema,model=A[0].model,runs=[A[1],B[1]],**(extra or {}))
# ---------------- shoves
def shove(kicks=(1.5,2.,2.5,3.)):
    base=dict(seed=0,name='Walkway',goal=np.array([8.8,0.]),waypoints=[(2.2,0.),(4.6,0.),(6.8,0.),(8.8,0.)],pillars=[('gate_n',8.,1.55,.22,.22,1.9,'pillar'),('gate_s',8.,-1.55,.22,.22,1.9,'pillar')],pedestrians=[])
    X.scenarios=lambda:[base];eps=[]
    for i,k in enumerate(kicks):
        got=[]
        for cls in(LabWalker,SonicWalker):
            plaza.shoves=lambda v:[(4.,v)];m,sc,rows,r=walk(0,cls,k,18.);n=[m.actuator(j).name for j in range(29)];run=Run('RL Lab 29-DoF' if cls is LabWalker else 'SONIC');prev=rows[0]['dist'];done=False
            for w in rows:
                q,v=w['qpos'],w['qvel'];down=q[2]<X.FALL_HEIGHT;rew=(-.5 if down else .2)+8*(prev-w['dist'])+(5 if r['reached'] is not None and not done and w['t']>=r['reached'] else 0);done=done or(r['reached'] is not None and w['t']>=r['reached']);prev=w['dist']
                run.log({'pelvis height':float(q[2]),'goal distance':w['dist'],'forward speed':float(v[0]),'sideways speed':float(v[1]),'lateral offset':float(q[1]),**{a:float(q[7+j]) for j,a in enumerate(n)}},{'command forward':float(w['cmd'][0]),'command sideways':float(w['cmd'][1]),'command turn':float(w['cmd'][2]),**{a:float(w['target'][j]) for j,a in enumerate(n)}},float(rew))
            out='Fell' if r['fell'] else 'Reached goal' if r['reached'] else 'Time limit';print('shove',k,run.name,out,r);got.append((run,finish(m,run,[w['qpos'] for w in rows],'Unitree G1 model: Unitree, BSD-3-Clause. Policies: unitree_rl_lab, Apache-2.0; NVIDIA GEAR-SONIC, NVIDIA Open Model License.',out)))
        eps.append(episode('Unitree G1, shove test',i,f'{k:g} m/s shove',.06,m,*got,dict(push=dict(t=4.,dir=[0,1]))))
    pack('humanoid',eps)
# ---------------- learning to stand
UPS=[(157,234),(490,598),(780,852),(1084,1177),(2005,2099),(2376,2491)]
def getup(early='05min'):
    C=clip(W/'lab/fallAndGetUp1_subject1.npz');m=flat();fit_motors(m,LAB);n=[m.actuator(j).name for j in range(29)];eps=[]
    for i,(a,b) in enumerate(UPS):
        ref=C[a:b+40].copy();ref[:,:2]-=ref[:,:2].mean(0);got=[]
        for stage,name in((early,f'{int(early[:2])} min of training'),('final','30 min of training')):
            pol=LabTracker(W/f'lab/supermimic-explicit-{stage}.pt');d=start(m,ref[0]);v=velocities(ref);d.qvel[:3]=v[0,:3];d.qvel[3:6]=mat(ref[0,3:7]).T@v[0,3:6];d.qvel[6:35]=v[0,6:];pol.reset(ref);run=Run(name);poses=[];T=int(((b-a)/50+3.5)*50);z=[]
            for f in range(T+1):
                q=pol(d.qpos,d.qvel,f);z.append(d.qpos[2])
                if f%2==0:
                    R=mat(d.qpos[3:7]);h=float(d.qpos[2]);run.log({'pelvis height':h,'target height':float(ref[min(f,len(ref)-1),2]),'tilt':float(np.arccos(np.clip(R[2,2],-1,1))),**{x:float(d.qpos[7+j]) for j,x in enumerate(n)}},{x:float(q[j]) for j,x in enumerate(n)},.04*max(h,0.)/.78);poses.append(d.qpos.copy())
                d.ctrl[:29]=q
                for _ in range(10):mj.mj_step(m,d)
            ok=all(h>.6 for h in z[-50:]);print('get-up',i+1,name,'stood up' if ok else 'stayed down',round(z[-1],2));got.append((run,finish(m,run,poses,'Unitree G1 model: Unitree, BSD-3-Clause. Policies: ImitationLab-G1 SuperMimic, CC BY-NC 4.0. Reference motion: LAFAN1, retargeted to G1.','Stood up' if ok else 'Stayed down')))
        [g[1].update(has_rewards=False,score=0) for g in got];eps.append(episode('Unitree G1, learning to stand',i,f'Fall {i+1}',.04,m,*got,dict(view=dict(yaw=-.42,tilt=.3,zoom=.82))))
    pack('getup',eps)
if __name__=='__main__':
    if 'getup' not in sys.argv: shove()
    getup()
