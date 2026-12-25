"""Run a benchmark sweep of two policies with `policydiff vla`, one paired file per job.

Each job is one suite and a few task ids, so a crash or a preempted GPU loses at most one
job, and rerunning the sweep skips jobs whose output already exists. Afterwards, summarize
everything with `policydiff scan <out_dir>`.

    python benchmarks/sweep.py benchmarks/libero.json --dry-run
    python benchmarks/sweep.py benchmarks/libero.json
    python benchmarks/sweep.py benchmarks/libero.json --shard 0/2   # GPU 0 of 2
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

DEFAULTS = {
    "env": "libero",
    "episodes": 10,
    "seed": 0,
    "device": "auto",
    "image_size": 224,
    "tasks_per_job": 1,
    "max_steps": None,
}


def load(path):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    for key in ("policy_a", "policy_b", "suites"):
        if key not in config:
            raise ValueError(f"{path} is missing {key!r}")
    if not config["suites"]:
        raise ValueError(f"{path} lists no suites")
    return config


def jobs(config, out_dir):
    """Expand a config into (label, output path, policydiff vla argv) per job."""
    base = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}}
    result = []
    for suite in config["suites"]:
        opts = {**base, **{k: v for k, v in suite.items() if k in DEFAULTS}}
        name = suite["task"]
        label = suite.get("label", name)
        ids = list(suite.get("task_ids") or range(suite.get("num_tasks", 10)))
        size = max(1, int(opts["tasks_per_job"]))
        for start in range(0, len(ids), size):
            chunk = ids[start:start + size]
            stem = "tasks-" + "-".join(str(i) for i in chunk) if len(chunk) > 1 else f"task-{chunk[0]:02d}"
            output = Path(out_dir) / label / f"{stem}.json"
            argv = [
                "vla", config["policy_a"], config["policy_b"], str(output),
                "--env", opts["env"], "--task", name,
                "--task-ids", *map(str, chunk),
                "--episodes", str(opts["episodes"]),
                "--seed", str(opts["seed"]),
                "--device", opts["device"],
                "--image-size", str(opts["image_size"]),
            ]
            if opts["max_steps"]:
                argv += ["--max-steps", str(opts["max_steps"])]
            if config.get("names"):
                argv += ["--names", *config["names"]]
            for sim_key, policy_key in (config.get("rename") or {}).items():
                argv += ["--rename", f"{sim_key}={policy_key}"]
            result.append((f"{label} {stem}", output, argv))
    return result


def shard(items, spec):
    if not spec:
        return items
    index, _, count = spec.partition("/")
    index, count = int(index), int(count)
    if not 0 <= index < count:
        raise ValueError("--shard takes I/N with 0 <= I < N")
    return items[index::count]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, help="Output directory (default: config's out_dir)")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running")
    parser.add_argument("--shard", metavar="I/N", help="Run every Nth job starting at I")
    parser.add_argument("--only", help="Run only jobs whose label contains this text")
    parser.add_argument("--force", action="store_true", help="Rerun jobs whose output exists")
    parser.add_argument("--keep-going", action="store_true", help="Continue after a failed job")
    args = parser.parse_args(argv)

    config = load(args.config)
    out_dir = args.out or Path(config.get("out_dir", "benchmarks/runs")) / args.config.stem
    planned = shard(jobs(config, out_dir), args.shard)
    if args.only:
        planned = [j for j in planned if args.only in j[0]]
    todo = [j for j in planned if args.force or not j[1].exists()]
    print(f"{config['policy_a']}  vs  {config['policy_b']}")
    print(f"{len(planned)} job(s), {len(planned) - len(todo)} already done, {len(todo)} to run → {out_dir}")
    failed = []
    for n, (label, output, vla_argv) in enumerate(todo, 1):
        cmd = [sys.executable, "-m", "policydiff", *vla_argv]
        if args.dry_run:
            print(shlex.join(["policydiff", *vla_argv]))
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.stem + ".partial.json")
        cmd[cmd.index(str(output))] = str(partial)
        print(f"\n[{n}/{len(todo)}] {label}", flush=True)
        started = time.monotonic()
        code = subprocess.call(cmd, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
        if code == 0 and partial.exists():
            partial.replace(output)
            print(f"[{n}/{len(todo)}] {label} done in {time.monotonic() - started:.0f} s", flush=True)
            continue
        partial.unlink(missing_ok=True)
        failed.append(label)
        print(f"[{n}/{len(todo)}] {label} failed with exit code {code}", file=sys.stderr, flush=True)
        if not args.keep_going:
            break
    if args.dry_run:
        return 0
    if failed:
        print(f"\n{len(failed)} job(s) failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nSummarize with: policydiff scan {out_dir} --extract {out_dir}-flips.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
