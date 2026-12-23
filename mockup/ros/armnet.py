"""pi0.5 and GR00T N1.7 putting eye drops on a shelf with a real SO-101, 30 recorded trials each, from ArmnetBench.

    python armnet.py DATA SO101_MODEL OUT.json.gz

DATA holds shelf.json (episode rows) and data/ (parquet and video files named as in look()).
"""
import base64,gzip,io,json,pathlib,sys
import av,numpy as np,mujoco as mj,pyarrow.parquet as pq
from PIL import Image
HERE=pathlib.Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parents[1]),str(HERE.parent/'so101')]
from policydiff import Run
from policydiff.geometry import attach_model
from build_simplify import simplify
D,MODEL,OUT=pathlib.Path(sys.argv[1]),sys.argv[2],sys.argv[3]
J=['Shoulder pan','Shoulder lift','Elbow flex','Wrist flex','Wrist roll','Gripper'];ROLL=-np.pi/2  # wrist zero is a quarter turn from the model's, matched to the footage
m=mj.MjModel.from_xml_path(MODEL);d=mj.MjData(m);lo,hi=m.jnt_range[:6].T;g=m.body('gripper').id
rad=lambda v:lo+np.append((v[:5]+100)/200,v[5]/100)*(hi-lo)+[0,0,0,0,ROLL,0]
S=json.loads((D/'shelf.json').read_text())
def table(e):
    t=pq.read_table(D/f"data/{e['data/chunk_index']:03d}-{e['data/file_index']:03d}.parquet",filters=[('episode_index','=',e['episode_index'])]).to_pydict();return np.array(t['observation.state'],float),np.array(t['action'],float)
def film(e,n):
    k='videos/observation.images.top/';v=av.open(str(D/f"data/top-{e[k+'file_index']:03d}.mp4"));s=v.streams.video[0];t0=e[k+'from_timestamp'];v.seek(max(0,int((t0-1)/s.time_base)),stream=s);out={}
    for f in v.decode(s):
        i=round((f.time-t0)*20)
        if i>=n:break
        if i>=0 and i%4==0:o=io.BytesIO();f.to_image().resize((400,225),Image.LANCZOS).save(o,'JPEG',quality=55,optimize=True);out[i]=base64.b64encode(o.getvalue()).decode()
    return out
def one(e,name,video):
    X,A=table(e);run=Run(name,'Hardware');Q=[];pics=film(e,len(X)) if video else {};rows=[]
    for i in range(0,len(X),2):
        q=rad(X[i]);d.qpos[:6]=q;mj.mj_kinematics(m,d);z=float((d.xpos[g]+d.xmat[g].reshape(3,3)@[.0035,0,-.088])[2]);Q.append(q);run.log({**dict(zip(J,map(float,X[i]))),'Fingertip height':z},dict(zip([j+' command' for j in J],map(float,A[i]))));rows.append([0,*np.round(X[i],2).tolist(),round(z,4),*np.round(A[i],2).tolist(),pics.get(i)])
    attach_model(run,m,Q,groups=[2],attribution='SO-101 model by The Robot Studio, Apache-2.0. Recordings: ArmnetBench v0.1, Apache-2.0.')
    return run,dict(name=name,source='Hardware',outcome={'successful':'Success','failure':'Failure','suboptimal':'Suboptimal'}[e['success_class']],score=0,has_rewards=False,frames=rows,motion=dict(poses=np.round(run.motion['poses'],3).tolist(),qpos=np.round(Q,3).tolist()))
P={p:[e for e in S if e['policy_type']==p] for p in('grootn1.7','pi0.5')};combo={};eps=[];model=None
for i,(a,b) in enumerate(zip(P['grootn1.7'],P['pi0.5'])):
    key=(a['success'],b['success']);video=combo.setdefault(key,i)==i;ra,A=one(a,'GR00T N1.7',video);rb,B=one(b,'π0.5',video)
    if model is None:
        model=ra.model
        for k in model['meshes']: model['meshes'][k]=simplify(model['meshes'][k],.006)
        for x in model['geoms']:
            if x['color'][0]>.8: x['color']=[.42,.43,.47,1]
        print('triangles',sum(len(x['faces']) for x in model['meshes'].values())//3)
    eps.append(dict(format=1,task='ArmnetBench, eye drops on the shelf',seed=i+1,dt=.1,signals=[J+['Fingertip height'],[j+' command' for j in J]],model=model,runs=[A,B],view=dict(yaw=-.5,tilt=.42,zoom=1)))
print({n:[r['runs'][k]['outcome'] for r in eps].count('Success') for k,n in enumerate(('GR00T','pi0.5'))},'video for trials',[v+1 for v in combo.values()],combo)
z=gzip.compress(json.dumps(eps,separators=(',',':'),ensure_ascii=False).encode(),9,mtime=0);pathlib.Path(OUT).write_bytes(z);print(round(len(z)/1e6,2),'MB')
