"""Optional adapters. All paired runs must share signal definitions and sampling interval."""
import json
import math
import operator
from pathlib import Path
import re

from .recorder import Run, record_gym

_V2_SHARD_RE = re.compile(r'episode_(\d+)\.parquet$')
_V3_SHARD_RE = re.compile(r'file-(\d+)\.parquet$')
_CHUNK_DIR_RE = re.compile(r'chunk-(\d+)$')


def vector(prefix, values):
    return {f'{prefix} {i}': float(x) for i,x in enumerate(values)}


def isaac_sample(run, env, actions, index=0, reward=0, robot='robot'):
    """Log one environment from Isaac Lab before applying the next action."""
    obj = env.unwrapped.scene[robot]
    q = obj.data.joint_pos[index].detach().cpu().tolist()
    run.log(dict(zip(obj.joint_names, q, strict=True)),
            vector('Action', actions[index].detach().cpu().tolist()), reward)


def _episode_id(episode):
    if isinstance(episode, bool):
        raise ValueError(f'Expected integer episode index, got {episode!r}')
    try:
        return operator.index(episode)
    except TypeError as exc:
        raise ValueError(f'Expected integer episode index, got {episode!r}') from exc


def _natural_key(path, root=None):
    rel = path.relative_to(root) if root is not None else path
    return tuple(
        tuple((0, int(tok), '') if tok.isdigit() else (1, 0, tok)
              for tok in re.split(r'(\d+)', part))
        for part in rel.parts
    )


def _lerobot_info(root):
    info_path = Path(root) / 'meta' / 'info.json'
    if not info_path.is_file():
        raise ValueError(f'Unrecognized LeRobot dataset layout in {root}: missing meta/info.json')
    try:
        info = json.loads(info_path.read_text(encoding='utf8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid LeRobot meta/info.json in {root}: {exc}') from exc
    if not isinstance(info, dict):
        raise ValueError(f'Invalid LeRobot meta/info.json in {root}: expected JSON object')
    return info


def _lerobot_fps(info):
    if not isinstance(info, dict):
        return None
    fps = info.get('fps')
    if isinstance(fps, (int, float)) and not isinstance(fps, bool) and math.isfinite(fps) and fps > 0:
        return float(fps)
    return None


def _lerobot_feature_names(info, feature, prefix, count):
    """Resolve signal names for a LeRobot feature from meta/info.json, falling back to numbered names."""
    fallback = [f'{prefix} {i}' for i in range(count)]
    if not isinstance(info, dict) or count <= 0:
        return fallback
    features = info.get('features')
    if not isinstance(features, dict):
        return fallback
    spec = features.get(feature)
    if not isinstance(spec, dict):
        return fallback
    raw = spec.get('names')
    candidates = None
    if isinstance(raw, list):
        if len(raw) == 1 and isinstance(raw[0], list):
            candidates = raw[0]
        else:
            candidates = raw
    elif isinstance(raw, dict) and raw:
        values = list(raw.values())
        if all(isinstance(v, list) for v in values):
            if len(values) == 1:
                candidates = values[0]
            else:
                flat = [item for group in values for item in group]
                if (all(isinstance(item, str) and item.strip() for item in flat)
                        and len(set(flat)) == len(flat)):
                    candidates = flat
                else:
                    candidates = [
                        f'{key}.{item}'
                        for key, group in raw.items()
                        for item in group
                        if isinstance(key, str) and key.strip()
                        and isinstance(item, str) and item.strip()
                    ]
    if (isinstance(candidates, list) and len(candidates) == count
            and all(isinstance(name, str) and name.strip() for name in candidates)
            and len(set(candidates)) == count):
        return list(candidates)
    return fallback


def _lerobot_interval(times, fps=None, sample_count=None):
    count = len(times) if times is not None else (sample_count or 0)
    if count < 2:
        raise ValueError('Need at least two samples')
    if times is None:
        if fps is not None:
            return 1.0 / fps
        raise ValueError('Missing timestamp column and valid fps in meta/info.json')
    if any(t is None for t in times):
        if all(t is None for t in times) and fps is not None:
            return 1.0 / fps
        raise ValueError('Missing timestamp values in LeRobot episode')
    return interval(times)


def _lerobot_layout(root):
    """Validate and classify a LeRobot dataset root directory as v2 or v3."""
    root = Path(root)
    info = _lerobot_info(root)
    data_dir = root / 'data'
    if not data_dir.is_dir():
        raise ValueError(f'Unrecognized LeRobot dataset layout in {root}: missing data directory')

    version_raw = info.get('codebase_version')
    version_major = None
    if version_raw is not None and str(version_raw).strip():
        ver = str(version_raw).strip().lower()
        if ver == '2' or ver.startswith(('v2', '2.')):
            version_major = 'v2'
        elif ver == '3' or ver.startswith(('v3', '3.')):
            version_major = 'v3'
        else:
            raise ValueError(f'Unsupported LeRobot dataset version in {root}: {version_raw!r}')

    data_path = str(info.get('data_path') or '')
    path_hint = None
    if '{file_index' in data_path or 'file-' in data_path:
        path_hint = 'v3'
    elif '{episode_index' in data_path or 'episode_' in data_path:
        path_hint = 'v2'

    shards = sorted(data_dir.glob('chunk-*/*.parquet'), key=lambda p: _natural_key(p, root))
    if not shards:
        candidates = sorted(data_dir.rglob('*.parquet'), key=lambda p: _natural_key(p, root))
        shards = [
            p for p in candidates
            if _V2_SHARD_RE.match(p.name) or _V3_SHARD_RE.match(p.name)
        ]
    if not shards:
        raise ValueError(f'Unrecognized LeRobot dataset layout in {root}: no parquet data shards found')

    v2_shards = [p for p in shards if _V2_SHARD_RE.match(p.name)]
    v3_shards = [p for p in shards if _V3_SHARD_RE.match(p.name)]
    meta_episodes_dir = root / 'meta' / 'episodes'
    meta_parquet = (
        sorted(meta_episodes_dir.rglob('*.parquet'), key=lambda p: _natural_key(p, root))
        if meta_episodes_dir.is_dir() else []
    )
    meta_jsonl = root / 'meta' / 'episodes.jsonl'
    has_jsonl = meta_jsonl.is_file()

    if v3_shards and not v2_shards:
        layout = 'v3'
    elif v2_shards and not v3_shards:
        layout = 'v2'
    elif version_major is not None:
        layout = version_major
    elif path_hint is not None:
        layout = path_hint
    elif meta_parquet:
        layout = 'v3'
    elif has_jsonl:
        layout = 'v2'
    else:
        raise ValueError(f'Unrecognized LeRobot dataset layout in {root}: expected v2 or v3 parquet shards')

    if version_major is not None and version_major != layout:
        raise ValueError(
            f'Inconsistent LeRobot dataset layout in {root}: '
            f'meta/info.json specifies {version_raw!r} but data shards match {layout}'
        )

    return dict(
        root=root,
        layout=layout,
        info=info,
        shards=shards,
        meta_parquet=meta_parquet,
        meta_jsonl=meta_jsonl if has_jsonl else None,
    )


def _extract_meta_entry(row):
    ep = row.get('episode_index')
    if ep is None or isinstance(ep, bool):
        raise ValueError(f'Invalid episode_index in LeRobot episode metadata: {ep!r}')
    ep_id = int(ep)
    chunk_idx = row.get('data/chunk_index')
    file_idx = row.get('data/file_index')
    if chunk_idx is None:
        chunk_idx = row.get('chunk_index')
    if file_idx is None:
        file_idx = row.get('file_index')
    nested = row.get('data')
    if isinstance(nested, dict):
        if chunk_idx is None:
            chunk_idx = nested.get('chunk_index')
        if file_idx is None:
            file_idx = nested.get('file_index')
    shard_hint = None
    if chunk_idx is not None and file_idx is not None:
        shard_hint = (int(chunk_idx), int(file_idx))
    length = row.get('length')
    if length is None:
        start = row.get('dataset_from_index')
        stop = row.get('dataset_to_index')
        if start is not None and stop is not None:
            length = int(stop) - int(start)
    elif length is not None:
        length = int(length)
    return ep_id, shard_hint, length


def _merge_meta_rows(rows):
    index = {}
    for row in rows:
        ep_id, shard_hint, length = _extract_meta_entry(row)
        entry = index.setdefault(ep_id, {'shards': [], 'length': None})
        if shard_hint is not None and shard_hint not in entry['shards']:
            entry['shards'].append(shard_hint)
        if length is not None and length > 0:
            entry['length'] = length if entry['length'] is None else max(entry['length'], length)
    return index


def _read_episodes_jsonl(path):
    rows = []
    try:
        text = Path(path).read_text(encoding='utf8')
    except OSError as exc:
        raise ValueError(f'Failed to read {path}: {exc}') from exc
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid JSON on line {lineno} of {path}: {exc}') from exc
        if not isinstance(obj, dict):
            raise ValueError(f'Expected JSON object on line {lineno} of {path}')
        rows.append(obj)
    return _merge_meta_rows(rows)


def _read_episodes_parquet(paths):
    import pyarrow.parquet as pq
    wanted = {
        'episode_index', 'data/chunk_index', 'data/file_index',
        'chunk_index', 'file_index', 'data', 'length',
        'dataset_from_index', 'dataset_to_index',
    }
    rows = []
    for meta_path in paths:
        pf = pq.ParquetFile(str(meta_path))
        available = set(pf.schema_arrow.names)
        if 'episode_index' not in available:
            raise ValueError(f'Missing episode_index column in LeRobot metadata: {meta_path}')
        cols = [c for c in wanted if c in available]
        rows.extend(pq.read_table(str(meta_path), columns=cols).to_pylist())
    return _merge_meta_rows(rows)


def _load_episode_index(dataset):
    if dataset['layout'] == 'v3':
        if dataset['meta_parquet']:
            return _read_episodes_parquet(dataset['meta_parquet'])
        if dataset['meta_jsonl'] is not None:
            return _read_episodes_jsonl(dataset['meta_jsonl'])
        return None
    if dataset['meta_jsonl'] is not None:
        return _read_episodes_jsonl(dataset['meta_jsonl'])
    if dataset['meta_parquet']:
        return _read_episodes_parquet(dataset['meta_parquet'])
    return None


def _shard_may_contain_episode(pf, episode):
    meta = pf.metadata
    if meta is None or meta.num_row_groups == 0:
        return False
    parquet_paths = [pf.schema.column(i).path for i in range(len(pf.schema))]
    if 'episode_index' not in parquet_paths:
        return True
    col_idx = parquet_paths.index('episode_index')
    for rg_idx in range(meta.num_row_groups):
        stats = meta.row_group(rg_idx).column(col_idx).statistics
        if stats is None or not stats.has_min_max:
            return True
        try:
            if stats.min <= episode <= stats.max:
                return True
        except TypeError:
            return True
    return False


def _read_shard_rows(shard_path, episode, shard_order):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(shard_path))
    names = set(pf.schema_arrow.names)
    for required in ('episode_index', 'observation.state', 'action'):
        if required not in names:
            raise ValueError(f'Missing required column {required!r} in {shard_path}')
    if not _shard_may_contain_episode(pf, episode):
        return []
    cols = ['observation.state', 'action']
    for optional in ('timestamp', 'frame_index', 'index'):
        if optional in names:
            cols.append(optional)
    table = pq.read_table(
        str(shard_path),
        filters=[('episode_index', '=', episode)],
        columns=cols,
    )
    if table.num_rows == 0:
        return []
    return [((shard_order, i), row) for i, row in enumerate(table.to_pylist())]


def _resolve_v3_shard(dataset, chunk_idx, file_idx, shard_lookup):
    info = dataset['info']
    root = dataset['root']
    data_path = info.get('data_path')
    if isinstance(data_path, str) and data_path:
        try:
            candidate = root / data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        except (KeyError, ValueError, IndexError):
            candidate = None
        if candidate is not None and candidate.is_file():
            return candidate
    default = root / 'data' / f'chunk-{chunk_idx:03d}' / f'file-{file_idx:03d}.parquet'
    if default.is_file():
        return default
    return shard_lookup.get((chunk_idx, file_idx))


def _resolve_v2_shards(dataset, episode):
    info = dataset['info']
    root = dataset['root']
    matches = []
    chunks_size = info.get('chunks_size', 1000)
    data_path = info.get('data_path')
    if (isinstance(data_path, str) and data_path
            and isinstance(chunks_size, int) and not isinstance(chunks_size, bool) and chunks_size > 0):
        try:
            candidate = root / data_path.format(
                episode_chunk=episode // chunks_size,
                episode_index=episode,
            )
        except (KeyError, ValueError, IndexError):
            candidate = None
        if candidate is not None and candidate.is_file():
            matches.append(candidate)
    for shard in dataset['shards']:
        m = _V2_SHARD_RE.match(shard.name)
        if m and int(m.group(1)) == episode and shard not in matches:
            matches.append(shard)
    return matches


def _collect_dataset_rows(dataset, episode):
    shards = dataset['shards']
    shard_pos = {p.resolve(): i for i, p in enumerate(shards)}
    visited = set()
    rows = []

    def read_once(path):
        key = path.resolve()
        if key in visited:
            return 0
        visited.add(key)
        found = _read_shard_rows(path, episode, shard_pos.get(key, len(shards)))
        rows.extend(found)
        return len(found)

    ep_index = _load_episode_index(dataset)
    if ep_index is not None and episode not in ep_index:
        raise ValueError(f'Episode {episode} not found in LeRobot dataset {dataset["root"]}')

    if dataset['layout'] == 'v2':
        for shard in _resolve_v2_shards(dataset, episode):
            read_once(shard)
        if not rows:
            for shard in shards:
                read_once(shard)
    else:
        shard_lookup = {}
        for shard in shards:
            fm = _V3_SHARD_RE.match(shard.name)
            cm = _CHUNK_DIR_RE.match(shard.parent.name)
            if fm and cm:
                shard_lookup[(int(cm.group(1)), int(fm.group(1)))] = shard

        entry = ep_index.get(episode) if ep_index is not None else None
        hinted_positions = []
        if entry and entry['shards']:
            for chunk_idx, file_idx in entry['shards']:
                resolved = _resolve_v3_shard(dataset, chunk_idx, file_idx, shard_lookup)
                if resolved is not None:
                    read_once(resolved)
                    pos = shard_pos.get(resolved.resolve())
                    if pos is not None:
                        hinted_positions.append(pos)
            if hinted_positions:
                pos = max(hinted_positions) + 1
                while pos < len(shards):
                    added = read_once(shards[pos])
                    if added == 0:
                        break
                    pos += 1
        expected_len = entry['length'] if entry else None
        if not rows or (expected_len is not None and len(rows) < expected_len):
            for shard in shards:
                read_once(shard)

    if not rows:
        raise ValueError(f'Episode {episode} not found in LeRobot dataset {dataset["root"]}')
    return rows


def _build_lerobot_run(indexed_rows, name, source, info=None):
    has_timestamp = all('timestamp' in row and row['timestamp'] is not None for _, row in indexed_rows)
    has_frame_index = all('frame_index' in row and row['frame_index'] is not None for _, row in indexed_rows)
    has_index = all('index' in row and row['index'] is not None for _, row in indexed_rows)

    if has_timestamp and has_frame_index:
        indexed_rows.sort(key=lambda item: (item[1]['timestamp'], item[1]['frame_index'], item[0]))
    elif has_timestamp:
        indexed_rows.sort(key=lambda item: (item[1]['timestamp'], item[0]))
    elif has_frame_index:
        indexed_rows.sort(key=lambda item: (item[1]['frame_index'], item[0]))
    elif has_index:
        indexed_rows.sort(key=lambda item: (item[1]['index'], item[0]))
    else:
        indexed_rows.sort(key=lambda item: item[0])

    rows = [row for _, row in indexed_rows]
    first_state = rows[0]['observation.state']
    first_action = rows[0]['action']
    if not isinstance(first_state, (list, tuple)) or not isinstance(first_action, (list, tuple)):
        raise ValueError('Expected sequence values for observation.state and action')
    if not first_state or not first_action:
        raise ValueError('Include state and action signals')

    state_names = _lerobot_feature_names(info, 'observation.state', 'State', len(first_state))
    action_names = _lerobot_feature_names(info, 'action', 'Action', len(first_action))

    result = Run(name, source)
    for row in rows:
        state_vals = row['observation.state']
        action_vals = row['action']
        if (not isinstance(state_vals, (list, tuple)) or not isinstance(action_vals, (list, tuple))
                or len(state_vals) != len(state_names) or len(action_vals) != len(action_names)):
            raise ValueError('Inconsistent state or action width in LeRobot episode')
        result.log(
            {k: float(v) for k, v in zip(state_names, state_vals, strict=True)},
            {k: float(v) for k, v in zip(action_names, action_vals, strict=True)},
        )

    has_any_timestamp_col = any('timestamp' in row for row in rows)
    times = [row.get('timestamp') for row in rows] if has_any_timestamp_col else None
    dt = _lerobot_interval(times, fps=_lerobot_fps(info), sample_count=len(rows))
    return result, dt


def lerobot_episodes(path):
    """List sorted episode indices in a LeRobot parquet shard or v2/v3 dataset directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'LeRobot path not found: {p}')
    if p.is_dir():
        dataset = _lerobot_layout(p)
        ep_index = _load_episode_index(dataset)
        if ep_index is not None:
            return sorted(ep_index)
        import pyarrow.parquet as pq
        episodes = set()
        for shard in dataset['shards']:
            pf = pq.ParquetFile(str(shard))
            if 'episode_index' not in pf.schema_arrow.names:
                raise ValueError(f'Missing required column "episode_index" in {shard}')
            col = pq.read_table(str(shard), columns=['episode_index'])['episode_index']
            episodes.update(int(x) for x in col.to_pylist() if x is not None)
        return sorted(episodes)
    if p.is_file():
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(p))
        if 'episode_index' not in pf.schema_arrow.names:
            raise ValueError(f'Missing required column "episode_index" in {p}')
        col = pq.read_table(str(p), columns=['episode_index'])['episode_index']
        return sorted({int(x) for x in col.to_pylist() if x is not None})
    raise ValueError(f'Unsupported LeRobot path: {p}')


def lerobot(path, episode, name, source='Hardware'):
    """Read one episode from a LeRobot parquet shard or v2/v3 dataset directory."""
    ep = _episode_id(episode)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'LeRobot path not found: {p}')
    if p.is_dir():
        dataset = _lerobot_layout(p)
        indexed_rows = _collect_dataset_rows(dataset, ep)
        return _build_lerobot_run(indexed_rows, name, source, info=dataset['info'])
    if p.is_file():
        indexed_rows = _read_shard_rows(p, ep, 0)
        if not indexed_rows:
            raise ValueError(f'Episode {ep} not found in {p}')
        return _build_lerobot_run(indexed_rows, name, source, info=None)
    raise ValueError(f'Unsupported LeRobot path: {p}')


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
