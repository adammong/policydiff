"""Optional adapters. All paired runs must share signal definitions and sampling interval."""
from .recorder import (
    BatchedRecorder,
    Run,
    _tolist,
    pair_runs,
    record_gym,
    record_vector_gym,
)


def vector(prefix, values):
    return {f'{prefix} {i}': float(x) for i,x in enumerate(values)}


def isaac_sample(run, env, actions, index=0, reward=0, robot='robot'):
    """Log one environment from Isaac Lab before applying the next action."""
    obj = env.unwrapped.scene[robot]
    q = obj.data.joint_pos[index].detach().cpu().tolist()
    run.log(dict(zip(obj.joint_names, q, strict=True)),
            vector('Action', actions[index].detach().cpu().tolist()), reward)


def isaac_batch_sample(
    recorder,
    env,
    actions,
    rewards=None,
    dones=None,
    robot='robot',
    *,
    truncated=None,
    indices=None,
):
    """Log all (or selected) Isaac Lab environments into a BatchedRecorder."""
    obj = env.unwrapped.scene[robot]
    joint_names = list(obj.joint_names)
    q_rows = _tolist(obj.data.joint_pos)
    act_rows = _tolist(actions)
    rew_rows = _tolist(rewards) if rewards is not None else None
    done_rows = _tolist(dones) if dones is not None else None
    trunc_rows = _tolist(truncated) if truncated is not None else None

    if indices is not None:
        selected = list(indices)
        q_rows = [q_rows[i] for i in selected]
        act_rows = [act_rows[i] for i in selected]
        if rew_rows is not None:
            rew_rows = [rew_rows[i] for i in selected]
        if done_rows is not None:
            done_rows = [done_rows[i] for i in selected]
        if trunc_rows is not None:
            trunc_rows = [trunc_rows[i] for i in selected]

    states = [dict(zip(joint_names, row, strict=True)) for row in q_rows]
    recorder.log(
        states,
        act_rows,
        rewards=rew_rows,
        dones=done_rows,
        truncated=trunc_rows,
    )
    return recorder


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
