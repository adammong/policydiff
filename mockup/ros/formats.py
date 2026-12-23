"""Write one ROS 2 bag in five other formats, so the same run can be read back from each.

    python formats.py run.mcap OUTDIR

Only the joint states and joint commands are copied, unchanged except that the LeRobot copy is
sampled at a fixed 100 Hz and stored as 32-bit floats, because the format requires a fixed rate.
"""
import csv, json, pathlib, sys

import h5py, numpy as np, pyarrow as pa, pyarrow.parquet as pq
from mcap.reader import make_reader
from rosbags.rosbag1 import Writer as Bag1
from rosbags.rosbag2 import StoragePlugin, Writer as Bag2
from rosbags.typesys import Stores, get_typestore

from policydiff.adapters import resample
from policydiff.ros_commands import JOINT_STATE, _open_topics, find_command_specs, read_run, _first

FPS = 100


def main(bag, out):
    out.mkdir(parents=True, exist_ok=True)
    topics, read = _open_topics(bag, "ros2_mcap")
    state = next(t for t, (kind, n) in topics.items() if kind == JOINT_STATE and n and t == "/joint_states")
    specs, _ = find_command_specs(topics, read, state, [str(n) for n in _first(read, state).name])
    keep = [state, *(s.topic for s in specs)]

    ros2, ros1 = get_typestore(Stores.ROS2_HUMBLE), get_typestore(Stores.ROS1_NOETIC)
    name = "ros2_sqlite"
    with Bag2(out / name, version=9, storage_plugin=StoragePlugin.SQLITE3) as w2, Bag1(out / "ros1.bag") as w1:
        c1, c2 = {}, {}
        with bag.open("rb") as fh:
            for schema, channel, message in make_reader(fh).iter_messages(topics=keep):
                t = channel.topic
                if t not in c1:
                    c2[t] = w2.add_connection(t, schema.name, typestore=ros2)
                    c1[t] = w1.add_connection(t, schema.name, typestore=ros1)
                w2.write(c2[t], message.log_time, message.data)
                w1.write(c1[t], message.log_time, bytes(ros2.cdr_to_ros1(message.data, schema.name)))

    run, times, _ = read_run(bag, "ros2_mcap", state, "run", "Hardware")
    S, A = run.schema
    F = np.array([f[1:-1] for f in run.frames], float)
    with (out / "table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", *(f"state.{n}" for n in S), *(f"action.{n}" for n in A)])
        w.writerows([t, *map(float, row)] for t, row in zip(times, F))

    fixed = resample(run, times, dt=1 / FPS)
    G = np.array([f[1:-1] for f in fixed.frames], float)
    with h5py.File(out / "aloha.hdf5", "w") as h:  # ALOHA's layout: no joint names, fixed rate
        h.attrs["sim"] = False
        h.attrs["fps"] = FPS
        h["observations/qpos"], h["action"] = G[:, :len(S)], G[:, len(S):]

    root, n = out / "lerobot", len(G)
    for d in ("data/chunk-000", "meta/episodes/chunk-000"):
        (root / d).mkdir(parents=True, exist_ok=True)
    vec = lambda X: pa.array([r.tolist() for r in X.astype("float32")], pa.list_(pa.float32()))
    pq.write_table(pa.table({
        "observation.state": vec(G[:, :len(S)]), "action": vec(G[:, len(S):]),
        "timestamp": pa.array(np.arange(n) / FPS, pa.float32()), "frame_index": np.arange(n),
        "episode_index": np.zeros(n, int), "index": np.arange(n), "task_index": np.zeros(n, int),
    }), root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.table({
        "episode_index": [0], "length": [n], "data/chunk_index": [0], "data/file_index": [0],
        "dataset_from_index": [0], "dataset_to_index": [n],
    }), root / "meta/episodes/chunk-000/file-000.parquet")
    feature = lambda names: {"dtype": "float32", "shape": [len(names)], "names": names}
    (root / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": FPS, "total_episodes": 1, "total_frames": n, "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None,
        "features": {"observation.state": feature(S), "action": feature(A)}}))
    print(f"{len(times)} samples, {len(S)} joints, {len(A)} commands ->", *sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
