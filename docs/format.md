# PolicyDiff Recording Format (v1)

PolicyDiff stores fixed-rate robot rollouts as UTF-8 JSON so any language, simulator, or hardware logging pipeline can produce files that work with `policydiff serve`, `export`, `diff`, `check`, `test`, `doctor`, and the browser viewer.

- **Machine-readable schema**: [`docs/format.schema.json`](format.schema.json) (JSON Schema Draft 2020-12)
- **Conformance fixtures**: `tests/fixtures/format/valid/` and `tests/fixtures/format/invalid/`
- **Reference implementation**: [`policydiff/recorder.py`](../policydiff/recorder.py), [`policydiff/artifacts.py`](../policydiff/artifacts.py), and [`policydiff/geometry.py`](../policydiff/geometry.py)

---

## 1. File Structure, Pairing, and Compression

A PolicyDiff recording file is UTF-8 JSON containing **strict RFC 8259 finite numbers only** (`NaN`, `Infinity`, and `-Infinity` are forbidden; the Python SDK writes with `allow_nan=False`).

### List-of-episodes vs. single-episode files

- **Standard form (recommended)**: a non-empty JSON array of episode objects (`[episode, ...]`).
  - Written by `save()`, `save_episodes()`, `save_run()`, `policydiff evaluate`, `policydiff vla`, and `policydiff playground`.
  - Accepted by **all** PolicyDiff commands and the browser viewer's **Import** button.
- **Single-episode form**: a bare episode JSON object (`{...}`).
  - Accepted by `policydiff.artifacts.traces()`, `policydiff diff`, `policydiff doctor`, and `policydiff test`, as well as `docs/format.schema.json`.
  - Note: `policydiff serve`, `policydiff export`, `policydiff check` (`policydiff.cli.read()`), and browser import require the standard array form with 2 runs per episode. Always emit a JSON array for maximum compatibility.

### Paired files vs. single-run files

- **Paired recording**: each episode has `runs` of length `2` (`[baseline_A, candidate_B]`). Required by `serve`, `export`, `check`, browser import, and single-file `diff` / `test`.
- **Single-run recording**: each episode has `runs` of length `1` (`[run]`). Written by `save_run()`. Pass two single-run files (or two training directories) to `policydiff diff a.json b.json` to pair them automatically.
- **Pairing keys**: every episode in a file MUST have a unique `(task, seed)` key (where legacy Hopper episodes without `task` use `None`). When pairing two single-run files, both files MUST have the exact same set of `(task, seed)` keys, and each matching pair MUST share identical `dt`, `signals`, and `model`.

### Gzip compression (`.json.gz`)

Large recordings (especially those with embedded 3D meshes or JPEG frames) may be compressed as standard gzip-compressed UTF-8 JSON (`.json.gz`). For example, the bundled UR5e mesh demo [`policydiff/arm.json.gz`](../policydiff/arm.json.gz) is a standard gzip archive of the JSON array produced by `save()` (compressed with `gzip.compress(..., mtime=0)` in [`example_arm.py`](../examples/example_arm.py) and decompressed on load by `policydiff serve --arm` / `export --arm`).

Decompressing a `.json.gz` file with `gunzip` or Python's `gzip.decompress()` yields a standard PolicyDiff `.json` file that passes `validate()` and `docs/format.schema.json`. All CLI trace inputs (`serve`, `diff`, `doctor`, `check`, `test`, `export`, `export-site`) read `.json.gz` transparently, and `save()`, `save_episodes()`, `save_run()`, and `policydiff tabular` gzip output automatically when the path ends in `.json.gz`.

### Streaming line-delimited format (`.pdrec.jsonl`, `.pdrec.jsonl.gz`)

For long hardware logs, C++ SDKs, and ROS 2 recorders where holding an entire episode in memory or losing the file on a crash is unacceptable, PolicyDiff defines a single-run line-delimited JSONL variant. See [Section 11](#11-streaming-line-delimited-format-pdrecjsonl--pdrecjsonlgz) for the byte-for-byte specification, truncation recovery rules, and conversion workflow.

---

## 2. Format Version (`format`)

Each episode object may carry an optional top-level integer field:

```json
"format": 1
```

- **Writers**: `episode()`, `save()`, `save_run()`, `save_episodes()`, and `policydiff vla` write `"format": 1`. When manually constructed episode dicts without `"format"` are passed to `save_episodes()`, `"format": 1` is added to the serialized output without mutating the caller's dicts.
- **Readers**: Loaders (`policydiff.artifacts.validate()`, `policydiff.cli.read()`, and the browser importer) treat an omitted `"format"` field as version `1` for backward compatibility with older files and bundled demos.
- **Strict typing & future versions**: `"format"` MUST be the JSON integer `1` (booleans such as `true`, strings such as `"1"`, floats such as `1.0`, `null`, `0`, or unknown future versions such as `2` are rejected with a `ValueError` reporting the unsupported format version).

---

## 3. Episode Object (Generic Format)

Generic episodes are identified by the presence of the `signals` key.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `format` | `integer` (`1`) | Optional | Format version. Defaults to `1` when omitted. |
| `task` | `string` | Yes | Human-readable task or environment name (e.g. `"UR5e · Tracking"`, `"Arm reach"`). Combined with `seed` as the episode pairing key. |
| `seed` | `integer` | Yes | Integer seed identifying the initial state / episode instance (booleans rejected). |
| `dt` | `number` | Yes | Fixed sampling interval in seconds: `0.00001 <= dt <= 60` (finite). Frame `i` (0-indexed) occurs at `t = i * dt` seconds (pre-action). |
| `signals` | `[string[], string[]]` | Yes | Two-element array `[state_signals, action_signals]`. Each group MUST be non-empty and contain unique, non-empty strings. Names may overlap *between* the state and action groups (e.g. a joint's position and position command sharing the joint name). |
| `runs` | `Run[]` | Yes | Array of `1` (single-run) or `2` (paired `[A, B]`) Run objects. |
| `same_input` | `(number[] \| null)[]` | Optional | Canonical episode-level counterfactual action predictions from policy B evaluated on run A's observations. Length MUST equal `len(runs[0].frames)`. Each element is either an array of `len(signals[1])` finite numbers matching `signals[1]` in order, or `null` if unavailable for that frame. Written by `evaluate_runners(..., same_input=True)`. |
| `timestamps` | `number[]` | Optional | Per-frame strictly increasing finite timestamps in seconds matching frame count and `dt`. |
| `clock_alignment` | `ClockAlignment` | Optional | Explicit alignment metadata recording `mode` (`"relative"` or `"shared"`), original start times (`origin_a`, `origin_b`), `offset_seconds` (`origin_b - origin_a`), and optional overlap bounds (`overlap_start`, `overlap_end` when aligned onto a shared absolute time window). |
| `model` | `Model` | Optional | Shared compiled 3D robot geometry for WebGL playback and joint heatmaps. When present, every run in `runs` MUST include `motion`. |

---

## 4. Run Object

Each entry in `episode.runs` describes one policy rollout.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | `string` | Yes | Policy or controller display label (e.g. `"Baseline"`, `"Candidate"`, `"SAC"`). |
| `source` | `string` | Yes | Rollout origin (e.g. `"Simulation"`, `"Hardware"`, `"MuJoCo Playground"`). |
| `outcome` | `string` | Yes | Episode outcome label (e.g. `"Recorded"`, `"Terminated"`, `"Time limit"`, `"Success at step 84"`). |
| `score` | `number` | Yes | Finite scalar episode return. In `Run.data()`, this is the undiscounted sum of frame rewards (`sum(f[0] for f in frames)`). |
| `has_rewards` | `boolean` | Optional | Whether frame rewards were measured. Omitted or `true` means rewards are available; `false` marks placeholder rewards as unscored (emitted by `Run.data()` when `has_rewards=False` or no frame was logged with a reward, e.g. CSV/Parquet imports without `--reward`). |
| `frames` | `Frame[]` | Yes | At least `2` frame rows (`len(frames) >= 2`). Runs A and B may have different lengths; comparisons and heatmaps operate over the shared prefix `min(len(A), len(B))`. |
| `policy` | `Policy` | Optional | Size and structure of the model behind this run, written by `policydiff import --policies` or `policydiff policies --add-to`. Holds `file`, `format`, `facts`, `parts` and sometimes `output` and `normalization` (the model's state and action statistics), and never weights. Each fact says whether it came from the model `file`, from a `config` file beside it, or from `you`. |
| `alt_actions` | `(number[] \| null)[]` | Optional | Per-run counterfactual / same-input action predictions from the paired policy evaluated on this run's observations. Length MUST equal `len(frames)`. Each element is either an array of `len(signals[1])` finite numbers matching `signals[1]` in order, or `null` if unavailable for that frame. When `episode.same_input` is omitted, readers use `runs[0].alt_actions` for **Same input** mode. |
| `timestamps` | `number[]` | Optional | Per-frame strictly increasing finite timestamps in seconds matching `len(frames)` and `dt`. |
| `time_origin` | `number` | Optional | Original first timestamp of the run in seconds (finite number). Preserved even on uniform grids so differing start times remain visible after relative-to-start pairing. |
| `resampling` | `Resampling` | Optional | Structured metadata recorded when the run was resampled onto a uniform time grid (`method`, `action_method`, `target_dt`, `source_samples`, `output_samples`, `source_irregular`). |
| `motion` | `Motion` | Optional (required if `episode.model` is present) | Per-frame 3D body poses and generalized coordinates for `model` playback. |
| `skeleton` | `Skeleton` | Optional | Lightweight 3D stick-figure rig (`parents` + body-origin `poses`) used by the viewer when `episode.model` is absent. |
| `model` | `Model` | Optional | Same `Model` schema as `episode.model`. In Python, `attach_model()` assigns `run.model` on each `Run` instance, and `episode()` / `save_run()` hoist the shared model to `episode.model` on disk so mesh data is not duplicated across runs A and B. |

> **Browser importer limits**: When loading via the viewer's **Import** button (`policydiff/app.js`), `name`, `source`, and `outcome` must be `1`–`59` characters long, and signal names must be `< 100` characters long.

---

## 5. Frame Row Layout (Generic Format)

Each element of `run.frames` in a generic episode is a flat positional JSON array:

```text
[reward, state_0, ..., state_{S-1}, action_0, ..., action_{A-1}, image_b64_or_null]
```

Where `S = len(signals[0])` and `A = len(signals[1])`:

- **Row width**: `S + A + 2` (minimum `4`, since `S >= 1` and `A >= 1`).
- **Index `0`**: `reward` — finite JSON number (`0.0` placeholder with `has_rewards: false` when rewards are not recorded).
- **Indices `1 .. S`**: state / observation signals corresponding positionally to `signals[0][0 .. S-1]` (finite JSON numbers).
- **Indices `1 + S .. S + A`**: action / command signals corresponding positionally to `signals[1][0 .. A-1]` (finite JSON numbers).
- **Index `1 + S + A` (last element, `-1`)**: optional per-frame camera image as an ASCII base64-encoded JPEG string (**without** a `data:image/jpeg;base64,` prefix — the viewer prepends that prefix automatically), or `null` when no image is attached.

All numeric entries MUST be finite JSON numbers (booleans and `null` are invalid in numeric slots).

---

## 6. Optional 3D and Counterfactual Sub-Objects

### 6.1 `model` (Compiled 3D Robot Geometry)

Produced by `policydiff.attach_model()` or `policydiff.geometry.bind_recordings()` and normally stored at `episode.model`.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `bodies` | `integer` (`>= 2`) | Yes | Total body count including body `0` (world). |
| `parents` | `integer[]` (length `bodies`) | Yes | Kinematic tree parent index per body. `parents[0] == 0`, and `0 <= parents[i] < i` for `i >= 1`. |
| `geoms` | `Geom[]` (non-empty) | Yes | Visual geometry primitives and meshes attached to non-world bodies. |
| `meshes` | `Record<string, Mesh>` | Yes | Map from string mesh ID (e.g. `"0"`) to triangle mesh data (`{}` if no mesh geoms are used). |
| `joints` | `Joint[]` | Yes | Scalar (hinge / slide) joints used for joint heatmaps and click-to-inspect (`[]` if none). |
| `actionUnit` | `string \| null` | Optional | Non-empty unit label enabling executed-action heatmaps (e.g. `"rad"`, `"Nm"`), or `null`. When non-null, every `joint.name` in `joints` MUST appear in `signals[1]`. |
| `attribution` | `string \| null` | Optional | Optional license/attribution text displayed in the viewer's Episode Data modal. |

**`Geom` object**:

- `body` (`integer`, `1 <= body < bodies`): owning non-world body index.
- `kind` (`string`): one of `"box"`, `"sphere"`, `"capsule"`, `"cylinder"`, `"ellipsoid"`, `"mesh"`.
- `size` (`[number, number, number]`): MuJoCo geom dimensions (box half-extents `[hx, hy, hz]`, sphere `[r, *, *]`, capsule/cylinder `[radius, half_length, *]`, ellipsoid `[rx, ry, rz]`, mesh bounding dimensions).
- `pos` (`[number, number, number]`): local translation `[x, y, z]` in meters relative to `body`.
- `quat` (`[number, number, number, number]`): local orientation quaternion `[w, x, y, z]` (scalar-first, MuJoCo convention).
- `color` (`[number, number, number, number]`): sRGB RGBA `[r, g, b, a]` in `[0, 1]`.
- `mesh` (`string`): key into `model.meshes`. Required if and only if `kind == "mesh"`.

**`Mesh` object**:

- `vertices` (`number[]`, length multiple of 3): flat `[x0, y0, z0, ...]` coordinates in MuJoCo's compiled local mesh frame.
- `faces` (`integer[]`, length multiple of 3): flat `[i0, i1, i2, ...]` 0-based triangle vertex indices (`0 <= idx` and `3 * idx < len(vertices)`).

**`Joint` object**:

- `name` (`string`, non-empty): scalar joint name.
- `body` (`integer`, `1 <= body < bodies`): body driven by this joint.
- `unit` (`"rad" | "m"`): `"rad"` for hinge joints, `"m"` for slide joints.
- `column` (`integer >= 0`): 0-based index into each frame's `run.motion.qpos[t]` (`column < len(qpos[t])`).

### 6.2 `motion` (Per-Run 3D Kinematics)

Required on every run whenever `episode.model` is present.

- `poses`: array of length `len(frames)`. `poses[t]` has length `model.bodies`; `poses[t][b]` is `[x, y, z, qw, qx, qy, qz]` (world-frame body origin in meters and scalar-first unit quaternion, Z-up, matching MuJoCo `data.xpos` and `data.xquat`).
- `qpos`: array of length `len(frames)`. `qpos[t]` is the full generalized coordinate vector (finite numbers, length `> max(j.column)` for all `j` in `model.joints`).

### 6.3 `skeleton` (Lightweight 3D Body-Origin Rig)

Produced by `policydiff.adapters.skeleton()`. Rendered by the viewer as an orbitable stick figure when `episode.model` is absent.

- `parents`: array of `B >= 2` integers (`-1 <= parents[i] < i`), where `-1` denotes a root body attached to the world (`model.body_parentid[1:] - 1`).
- `poses`: array of length `len(frames)`. `poses[t]` has length `B`; `poses[t][b]` is `[x, y, z]` (world-frame body origin in meters, finite numbers).

### 6.4 `same_input` and `alt_actions` (Counterfactual / Same-Input Predictions)

Generic recordings support counterfactual action predictions (policy B evaluated on run A's recorded observations) via two equivalent fields sharing the same `(number[] | null)[]` layout:

- **Canonical episode-level `episode.same_input`**: written by `policydiff.evaluate_runners(..., same_input=True)`. Length MUST equal `len(runs[0].frames)`.
- **Per-run `runs[i].alt_actions`**: optional per-run array of length `len(runs[i].frames)` storing the paired policy's action prediction evaluated on run `i`'s observation at each frame.

For both fields, each entry at frame `t` is either:

- an array of `len(signals[1])` finite numbers ordered identically to `signals[1]`, or
- `null` when a prediction is unavailable at frame `t`.

Resolution and pairing rules:

- If both `episode.same_input` and `runs[0].alt_actions` are present, they MUST agree.
- Readers (`policydiff diff --same-input`, `policydiff test`, and the browser viewer's **Same input** mode) use `episode.same_input` when present and fall back to `runs[0].alt_actions`, comparing only non-null frames (and requiring at least one non-null frame).
- When `policydiff.artifacts.paired()` combines two independent single-run generic files, any `same_input` and per-run `alt_actions` fields are stripped because predictions from separate files cannot be verified as belonging to the paired policy.

### 6.5 `clock_alignment` and `time_origin` (Time Origin Tracking)

When runs are imported from timestamped logs (such as `policydiff tabular`), each run stores its original first timestamp in seconds as `run.time_origin` (omitted when `None` for backward compatibility).

When two runs are paired, `episode.clock_alignment` records how their clocks were aligned:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `mode` | `"relative" \| "shared"` | Yes | `"relative"` pairs runs starting from each run's first sample; `"shared"` resamples both runs onto their overlapping absolute time window. |
| `origin_a` | `number` | Yes | Original start timestamp of run A, in seconds (finite). |
| `origin_b` | `number` | Yes | Original start timestamp of run B, in seconds (finite). |
| `offset_seconds` | `number` | Yes | `origin_b - origin_a` in seconds (finite). |
| `overlap_start` | `number` | Optional (pair with `overlap_end`) | Start of the overlapping absolute time window `[max(t0_a, t0_b), min(t1_a, t1_b)]` in seconds. |
| `overlap_end` | `number` | Optional (pair with `overlap_start`) | End of the overlapping absolute time window in seconds (`>= overlap_start`). |

### 6.6 `resampling` (Per-Run Resampling Metadata)

Written automatically by `policydiff.resample()`, `policydiff.align_pair()`, `policydiff tabular` (`--dt` / `--resample-irregular`), `lerobot()`, `ros2_mcap()`, and `merge_topic_streams()` whenever a run is resampled onto a uniform grid:

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `method` | `"linear" \| "zoh"` | Yes | Interpolation method used for continuous state signals. Rewards are never interpolated: each one moves to its nearest output frame, which preserves their sum. |
| `action_method` | `"linear" \| "zoh"` | Yes | Interpolation method used for action commands (default `"zoh"`). |
| `target_dt` | `number` | Yes | Uniform sampling interval in seconds (`0.00001 <= target_dt <= 60`). |
| `source_samples` | `integer` (`>= 2`) | Yes | Number of input samples before resampling. |
| `output_samples` | `integer` (`>= 2`) | Yes | Number of output frames after resampling (must match `len(run.frames)`). |
| `source_irregular` | `boolean` | Yes | `true` when the input timestamps failed the regularity check before resampling. |

---

## 7. Units, Coordinate, and Naming Conventions

- **Alignment**: Paired runs MUST use identical signal names, signal order, physical units, coordinate frames, time origin (`t = 0` at frame `0`), and fixed sampling interval `dt`. Resample irregular logs externally before saving.
- **Timestamps**: Frame `i` represents the pre-action state at `t = i * dt` seconds, paired with the action issued at step `i` and the resulting transition reward.
- **Units in labels**: Include units in signal labels for clarity in charts and tables, e.g. `"Joint 1 (rad)"`, `"Motor 1 (Nm)"`, `"Torso height (m)"`.
- **3D model binding (`--model` / `bind_recordings()`) and click-to-inspect**:
  - For scalar hinge and slide joints, name state columns after the exact model joint names (e.g. `"shoulder_pan_joint"`, `"elbow"`), using **radians** for hinges and **meters** for slides.
  - To enable executed-action heatmaps (`actionUnit`), name action columns after the exact joint names as well and supply a single common unit string (e.g. `"rad"` or `"Nm"`).
  - For free and ball joints, `policydiff.mjx` names columns `<joint> x (m)`, `<joint> y (m)`, `<joint> z (m)`, `<joint> qw`, `<joint> qx`, `<joint> qy`, `<joint> qz`, and actions `<actuator> action`.
- **3D coordinate frame**: Right-handed world coordinates with **+Z up**, positions in **meters**, angles in **radians**, and quaternions in scalar-first **`[w, x, y, z]`** order.

---

## 8. Legacy Hopper Format (35-Wide Rows)

The bundled Hopper demo ([`policydiff/episodes.json`](../policydiff/episodes.json)) and `policydiff evaluate` use a specialized Hopper-v4 format identified by the **absence** of the `signals` key on the episode object.

- Episode object fields: `seed` (integer), `dt` (number, `0.008` in Hopper-v4), `runs` (array of 1 or 2 runs), optional `format` (`1`), optional `task` (omitted in bundled data; defaults to `"Hopper"` in display/diff output), optional `timestamps` (`number[]`), optional `clock_alignment` (`ClockAlignment`).
- Run object fields: `name`, `source`, `outcome`, `score`, `frames`, optional `has_rewards` (`boolean`), optional `timestamps` (`number[]`), optional `time_origin` (`number`), optional `resampling` (`Resampling`).
- Each frame row has **exact length 35**:

| Columns | Count | Type | Meaning |
| --- | --- | --- | --- |
| `0..5` | 6 | `number` | MuJoCo `qpos`: `[x (m), torso_height_z (m), pitch (rad), hip (rad), knee (rad), ankle (rad)]` |
| `6..11` | 6 | `number` | MuJoCo `qvel`: `[x_vel (m/s), z_vel (m/s), pitch_rate (rad/s), hip_rate (rad/s), knee_rate (rad/s), ankle_rate (rad/s)]` |
| `12..14` | 3 | `number` | Executed actions `[hip, knee, ankle]` normalized to `[-1, 1]` |
| `15..17` | 3 | `number \| null` | Alternate policy's deterministic action predictions `[hip, knee, ankle]` on this frame's observation (`null` disables Same-input mode) |
| `18..33` | 16 | `number` | 2D world capsule endpoints `[x0, z0, x1, z1]` (m) for 4 links in order: torso (`18..21`), thigh (`22..25`), shin (`26..29`), foot (`30..33`) |
| `34` | 1 | `number` | Transition reward |

Notes:
- Hopper-v4 policy observations are derived as `qpos[1:6]` (omitting horizontal position `x`) concatenated with `clip(qvel, -10, 10)` (11 values total).
- When `policydiff.artifacts.paired()` combines two separate single-run Hopper files, columns `15..17` are cleared to `null` because alternate predictions from independent files cannot be verified as belonging to the paired actor.

New integrations should always emit the **generic format** rather than the legacy Hopper layout.

---

## 9. Minimal Complete Example

```json
[
  {
    "format": 1,
    "task": "Arm reach",
    "seed": 42,
    "dt": 0.02,
    "signals": [
      ["Joint 1 (rad)", "Joint 2 (rad)"],
      ["Motor 1 (Nm)", "Motor 2 (Nm)"]
    ],
    "runs": [
      {
        "name": "Baseline",
        "source": "Simulation",
        "outcome": "Recorded",
        "score": 1.5,
        "frames": [
          [0.5, 0.0, 0.1, 0.2, -0.1, null],
          [1.0, 0.1, 0.2, 0.15, -0.05, null]
        ]
      },
      {
        "name": "Candidate",
        "source": "Hardware",
        "outcome": "Recorded",
        "score": 1.8,
        "frames": [
          [0.6, 0.0, 0.1, 0.22, -0.11, null],
          [1.2, 0.12, 0.19, 0.14, -0.04, null]
        ]
      }
    ]
  }
]
```

---

## 10. Validation & Conformance

### Schema vs. runtime validation

`docs/format.schema.json` validates all structural, type, range, and uniqueness constraints expressible in JSON Schema Draft 2020-12 (including `format === 1`, `dt` bounds, unique non-empty signal names, `>= 2` frames, generic frame row structure, 35-wide legacy Hopper rows, `model`/`motion`/`skeleton`/`same_input`/`alt_actions`/`timestamps` shapes, and requiring `motion` when `model` is present).

`policydiff.artifacts.validate()` and `policydiff.geometry.check_geometry()` additionally enforce cross-field invariants that depend on runtime lengths or indices:

- Exact generic frame width: `len(row) == len(signals[0]) + len(signals[1]) + 2` with the image/null slot strictly at index `-1`.
- Non-finite floating-point values (`NaN`, `±Inf`) when loaded from non-strict JSON parsers.
- Unique `(task, seed)` keys across episodes in a file (`traces()`).
- Exact length and index consistency for `model`/`motion` (`len(parents) == bodies`, `0 <= parents[i] < i`, `1 <= body < bodies`, `len(motion.poses) == len(motion.qpos) == len(frames)`, `len(motion.poses[t]) == bodies`, `joint.column < len(qpos[t])`).
- Exact length and tree ordering for `skeleton` (`-1 <= parents[i] < i`, `len(poses) == len(frames)`, `len(poses[t]) == len(parents)`).
- Exact length, action width, finiteness, and mutual agreement for `same_input` and `alt_actions` (`len == len(frames)` and each non-null entry has length `len(signals[1])`).
- Exact length, monotonicity, uniformity, and `dt` consistency for `timestamps`.
- Finite numeric validation for `time_origin` and `clock_alignment` (rejecting booleans, non-finite values, invalid `mode`, partial overlap bounds, or `overlap_end < overlap_start`).

### Validating your recordings

```bash
# Built-in dependency-free validation
policydiff doctor pair.json

# JSON Schema validation (optional schema extra)
python -m pip install '.[schema]'
python -c '
import json, jsonschema
from pathlib import Path
schema = json.loads(Path("docs/format.schema.json").read_text())
data = json.loads(Path("pair.json").read_text())
jsonschema.Draft202012Validator(schema).validate(data)
print("Valid!")
'
```

Third-party SDKs and converters can reuse the fixtures in `tests/fixtures/format/valid/` (all must pass) and `tests/fixtures/format/invalid/` (all must fail) as a conformance test suite.

---

## 11. Streaming Line-Delimited Format (`.pdrec.jsonl` / `.pdrec.jsonl.gz`)

The streaming format stores **one single-run generic episode** as UTF-8, LF-terminated (`\n`) JSON Lines so writers can flush each frame incrementally to disk without buffering the entire rollout in memory.

- **Canonical extensions**: `.pdrec.jsonl` (plain UTF-8) and `.pdrec.jsonl.gz` (gzip-compressed). Readers also accept `.jsonl` and `.jsonl.gz`.
- **Strict JSON**: Every line MUST be a single valid JSON object containing **finite RFC 8259 numbers only** (`NaN`, `Infinity`, and `-Infinity` are forbidden on both write and read; Python writes with `json.dumps(..., allow_nan=False, separators=(",", ":"))`).
- **Incremental flushing**: Writers emit line 1 (header) as soon as the signal schema is known, flush after each frame line, and write the optional summary line on clean shutdown. For `.pdrec.jsonl.gz`, flush with zlib `Z_SYNC_FLUSH` (followed by flushing the underlying file descriptor) so readers can read complete frames even before the gzip trailer is written.
- **Blank lines**: Whitespace-only lines are ignored by readers.

### 11.1 Record layout

Each non-empty line is a JSON object discriminated by `"type"`:

#### Line 1 — `header` (required)

```json
{"type":"header","format":1,"task":"Arm reach","seed":0,"dt":0.02,"signals":[["Joint 1 (rad)","Joint 2 (rad)"],["Motor 1 (Nm)","Motor 2 (Nm)"]],"run":{"name":"Hardware","source":"Hardware","outcome":"Recorded"}}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `type` | `"header"` | Yes | Record discriminator. Must appear only on the first non-empty line. |
| `format` | `integer` (`1`) | Optional | Format version. Defaults to `1` when omitted; strict integer `1` required if present. |
| `task` | `string` | Yes | Task or environment name. |
| `seed` | `integer` | Yes | Integer seed (booleans rejected). |
| `dt` | `number` | Yes | Fixed sampling interval in seconds: `0.00001 <= dt <= 60` (finite). |
| `signals` | `[string[], string[]]` | Yes | Two non-empty groups `[state_signals, action_signals]` of unique, non-empty strings. |
| `run` | `object` | Yes | Run metadata: required strings `name` and `source`, optional string `outcome` (defaults to `"Recorded"`). |
| `has_rewards` | `boolean` | Optional | Optional hint indicating whether frames carry measured rewards (`false` for logs with placeholder `0.0` rewards). Validated as a boolean. `false` is carried into the loaded run as `has_rewards: false`, so `check`, `diff` and `test` report the episode as unscored instead of comparing placeholder zeros. |
| *extra keys* | JSON value | Optional | Additional finite-JSON metadata keys (e.g. robot model or commit SHA) are permitted in the header and ignored when normalizing to the canonical `genericEpisode` schema. |

#### Lines `2 .. N+1` — `frame` (at least 2 required)

```json
{"type":"frame","frame":[0.5,0.0,0.1,0.2,-0.1,null]}
```

With optional finite timestamp:

```json
{"type":"frame","frame":[0.5,0.0,0.1,0.2,-0.1,null],"timestamp":0.0}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `type` | `"frame"` | Yes | Record discriminator. |
| `frame` | `Frame` | Yes | Generic frame row `[reward, *state, *action, image_b64_or_null]` with exact length `len(signals[0]) + len(signals[1]) + 2`. Numeric slots must be finite numbers (booleans/null rejected); last slot must be an ASCII base64 JPEG string (no `data:` prefix) or `null`. |
| `timestamp` | `number` | Optional | Finite frame timestamp in seconds (booleans rejected). Must be present on either all frame lines or none; collected into `run.timestamps` on load. |

#### Final line — `summary` (optional)

```json
{"type":"summary","outcome":"Time limit","score":1.5,"frames":2}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `type` | `"summary"` | Yes | Record discriminator. Must be the last non-empty line in the file; no records may follow it. |
| `outcome` | `string` | Optional | Overrides `header.run.outcome`. |
| `score` | `number` | Optional | Finite scalar return overriding `sum(f[0] for f in frames)`. |
| `frames` | `integer` | Optional | Total frame count; must exactly equal the number of `frame` lines read. |
| `has_rewards` | `boolean` | Optional | Overrides `header.has_rewards`. Written as `true` when the first frame had no reward but a later one did. |

When the `summary` line is absent (for example, while a writer is still running or after a crash), readers compute `score` as `sum(f[0] for f in frames)` and use `header.run.outcome` (defaulting to `"Recorded"`).

### 11.2 Truncation recovery & corruption rules

- **Truncated final line**: If the very last non-empty line is truncated UTF-8 or malformed JSON (for example, a process killed mid-write) and at least `2` valid frames were parsed before it, readers drop that partial line and recover the recording cleanly.
- **Truncated gzip stream**: For `.pdrec.jsonl.gz` / `.jsonl.gz`, readers decompress line-by-line and keep all complete lines yielded before a trailing `EOFError` / `zlib.error` / `OSError`. If the gzip header itself is corrupt (no lines yielded) or fewer than `2` valid frames were parsed, loading fails with `ValueError`.
- **Corrupt non-final lines**: Malformed JSON anywhere before the final non-empty line is always rejected with `ValueError`.
- **Non-finite constants**: `NaN`, `Infinity`, and `-Infinity` are always rejected with `ValueError` on every line, including the final line.
- **Semantic errors**: Missing or duplicate headers, unknown `type` values, unsupported `format` versions, wrong frame widths, mismatched `summary.frames`, inconsistent per-frame `timestamp` presence, records after `summary`, and files with fewer than `2` valid frames are always rejected.

### 11.3 Python API and CLI conversion

```python
from policydiff import Run, StreamingRun, convert_jsonl, read_jsonl

# Option 1: StreamingRun context manager
with StreamingRun(
    "hardware.pdrec.jsonl",
    name="Policy A",
    source="Hardware",
    dt=0.02,
    seed=0,
    task="Pick",
) as stream:
    stream.log({"Joint 1 (rad)": 0.0}, {"Motor 1 (Nm)": 0.1}, reward=0.0, timestamp=0.0)
    stream.log({"Joint 1 (rad)": 0.1}, {"Motor 1 (Nm)": 0.2}, reward=0.5, timestamp=0.02)

# Option 2: open_stream() from an existing Run
run = Run("Policy B", source="Hardware")
with run.open_stream("hardware_b.pdrec.jsonl.gz", dt=0.02, seed=0, task="Pick") as stream:
    stream.log({"Joint 1 (rad)": 0.0}, {"Motor 1 (Nm)": 0.12}, reward=0.0)
    stream.log({"Joint 1 (rad)": 0.09}, {"Motor 1 (Nm)": 0.19}, reward=0.4)

# Read directly (returns standard [episode] list)
episodes = read_jsonl("hardware.pdrec.jsonl")
```

All CLI commands (`diff`, `doctor`, `test`, `compare`, `check`, `serve`, `export`, `export-site`) read `.pdrec.jsonl[.gz]` and `.jsonl[.gz]` transparently. Convert to standard `.json` or `.json.gz` with:

```bash
# Single-run streaming log -> compressed JSON
policydiff convert hardware.pdrec.jsonl hardware.json.gz

# Pair two single-run streaming logs -> paired compressed JSON
policydiff convert baseline.pdrec.jsonl candidate.pdrec.jsonl.gz pair.json.gz
```

Conformance fixtures live in `tests/fixtures/format/valid/streaming_minimal.pdrec.jsonl` and `tests/fixtures/format/invalid/streaming_*.pdrec.jsonl`.
