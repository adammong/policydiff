"""Rebuild the demo. pip install gymnasium==1.2.2 mujoco==3.3.7 numpy==2.5.5 imageio"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import hashlib,io,zipfile,json,urllib.request
from pathlib import Path
import gymnasium as gym
import numpy as np
import mujoco

hashes = dict(sac='79157a5e47acb2a89d272891d3573040ab2638f592f440989365638084a3fd54',
              td3='485b7c8f76dac287a19338604d0f40913a74928cee5ffa42775993ae45ac241e')

def load(name):
    path=Path(name+'.zip')
    data=path.read_bytes() if path.exists() else urllib.request.urlopen(
        f'https://huggingface.co/sb3/{name}-Hopper-v3/resolve/main/{name}-Hopper-v3.zip').read()
    if hashlib.sha256(data).hexdigest()!=hashes[name]: raise ValueError('Unexpected checkpoint hash')
    # Only read the six float32 storages of the deterministic actor. No pickle loading.
    policy=zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(data)).read('policy.pth')))
    layers=[]
    for i in range(0,6,2):
        w,b=[np.frombuffer(policy.read(f'archive/data/{j}'),'<f') for j in (i,i+1)]
        layers.append((w.reshape(len(b),-1),b))
    def predict(x):
        x=np.asarray(x,dtype='f')
        for w,b in layers[:-1]:
            x=np.maximum(w@x+b,0)
        w,b=layers[-1]
        return np.tanh(w@x+b)
    return predict

def rollout(env,seed,actors,idx):
    obs,_=env.reset(seed=seed)
    frames=[]
    total=0
    for _ in range(1000):
        m=env.unwrapped
        mujoco.mj_forward(m.model,m.data)
        points=[]
        for j in range(1,5):
            center=m.data.geom_xpos[j]
            offset=m.data.geom_xmat[j].reshape(3,3)[:,2]*m.model.geom_size[j,1]
            for p in (center-offset,center+offset):
                points.extend(p[[0,2]])
        actions=[p(obs) for p in actors]
        frame=np.r_[m.data.qpos,m.data.qvel,actions[idx],actions[1-idx],points]
        obs,r,done,truncated,_=env.step(actions[idx])
        total+=r
        frames.append(np.r_[frame,r].round(6).tolist())
        if done or truncated:break
    return dict(name=['SAC','TD3'][idx],source='Simulation',frames=frames,
                outcome='Terminated' if done else 'Time limit',score=round(total,2))

def evaluate(output,seeds,reverse=False):
    env=gym.make('Hopper-v4')
    actors=list(map(load,hashes))
    episodes=[]
    for seed in seeds:
        runs=[rollout(env,seed,actors,i) for i in ([1,0] if reverse else [0,1])]
        print(seed,[(len(r['frames']),r['score']) for r in runs])
        episodes.append(dict(seed=seed,dt=env.unwrapped.dt,runs=runs))
    env.close()
    Path(output).write_text(json.dumps(episodes,separators=(',',':')))
