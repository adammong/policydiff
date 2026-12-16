"""Optional adapters. All paired runs must share signal definitions and sampling interval."""
from .hdf5 import hdf5, hdf5_episodes
from .recorder import Run, record_gym


def vector(prefix, values):
    return {f'{prefix} {i}': float(x) for i,x in enumerate(values)}


def isaac_sample(run, env, actions, index=0, reward=0, robot='robot'):
    """Log one environment from Isaac Lab before applying the next action."""
    obj = env.unwrapped.scene[robot]
    q = obj.data.joint_pos[index].detach().cpu().tolist()
    run.log(dict(zip(obj.joint_names, q, strict=True)),
            vector('Action', actions[index].detach().cpu().tolist()), reward)


def lerobot(path, episode, name, source='Hardware'):
    """Read one LeRobot parquet shard and infer a regular frame interval."""
    import pyarrow.parquet as pq
    table = pq.read_table(path, filters=[('episode_index','=',episode)],
                          columns=['timestamp','observation.state','action'])
    rows = table.sort_by('timestamp').to_pylist()
    result = Run(name,source)
    for row in rows:
        result.log(vector('State',row['observation.state']), vector('Action',row['action']))
    return result, interval([r['timestamp'] for r in rows])


def interval(times):
    if len(times)<2:
        raise ValueError('Need at least two samples')
    dt=(times[-1]-times[0])/(len(times)-1)
    if dt<=0 or any(abs(t-times[0]-i*dt) > dt*.1 for i,t in enumerate(times)):
        raise ValueError('Resample irregular timestamps before comparison')
    return dt


def ros2_mcap(path, name, topic='/joint_states', source='Hardware'):
    """Read CDR JointState packets with effort measurements, using MCAP log time."""
    from mcap_ros2.reader import read_ros2_messages
    result = Run(name,source)
    times = []
    for event in read_ros2_messages(str(path),topics=[topic]):
        msg=event.ros_msg
        names=list(msg.name)
        if len(set(names))!=len(names) or not names:
            raise ValueError('Expected unique joint names')
        state=dict(zip(names,msg.position,strict=True))
        effort=dict(zip(names,msg.effort,strict=True))
        result.log(dict(sorted(state.items())),{f'{k} effort':effort[k] for k in sorted(names)})
        times.append(event.log_time_ns)
    return result, interval(times)*1e-9


def sb3(path, algo, env, name, seed, steps=1000):
    """Load a trusted local Stable-Baselines3 archive in a flat Box environment."""
    from stable_baselines3 import PPO, SAC, TD3
    model={'ppo':PPO,'sac':SAC,'td3':TD3}[algo.lower()].load(path,device='cpu')
    return record_gym(env,lambda obs:model.predict(obs,deterministic=True)[0],name,seed,steps)


def skeleton(run, model_path, qpos):
    """Compute animated body origins from full MuJoCo qpos rows (world frame)."""
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(model_path))
    data=mujoco.MjData(model)
    positions=[]
    for row in qpos:
        if len(row)!=model.nq:
            raise ValueError(f'Expected {model.nq} qpos values')
        data.qpos[:]=row
        mujoco.mj_forward(model,data)
        positions.append(data.xpos[1:].round(6).tolist())
    if len(positions)!=len(run.frames) or model.nbody<3:
        raise ValueError('Expected one pose per frame and at least two moving bodies')
    run.skeleton=dict(parents=(model.body_parentid[1:]-1).tolist(), poses=positions)
    return run


def tracking(a, b, signal, dt, max_shift=20):
    """Estimate B's lag vs A by minimizing RMSE over a fixed central window."""
    from math import sqrt
    if a.schema != b.schema or dt<=0 or max_shift<0:
        raise ValueError('Check signal schemas, interval and lag range')
    index = a.schema[0].index(signal)+1
    length = min(len(a.frames),len(b.frames))-2*max_shift
    if length<3:
        raise ValueError('Reduce max_shift or supply more samples')
    def rmse(shift):
        return sqrt(sum((a.frames[i][index]-b.frames[i+shift][index])**2
                        for i in range(max_shift,max_shift+length))/length)
    lag=min(range(-max_shift,max_shift+1),key=lambda i:(rmse(i),abs(i)))
    return dict(lag_seconds=lag*dt,rmse=rmse(0),aligned_rmse=rmse(lag),samples=length)
