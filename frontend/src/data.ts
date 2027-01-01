export type Frame = number[];
// Bundled articulated demos support all six MuJoCo geom kinds.
export type DemoModel = {
  bodies: number;
  parents?: number[];
  joints?: { name: string; body: number; unit: string; column: number }[];
  meshes: Record<string, { vertices: number[]; faces: number[] }>;
  geoms: ({
    body: number;
    quat: number[];
    pos: number[];
    color: number[];
  } & (
    | { kind: "mesh"; mesh: string }
    | {
        kind: "box" | "sphere" | "ellipsoid" | "cylinder" | "capsule";
        size: number[];
      }
  ))[];
};
export type Run = {
  motion?: { poses: number[][][] };
  name: string;
  score: number;
  outcome: string;
  frames: Frame[];
  has_rewards?: boolean;
};
export type Episode = {
  model?: DemoModel;
  gripperEvents?: { row: number; run: number; label: string; column: number }[];
  seed: number;
  task?: string;
  dt: number;
  runs: [Run, Run];
  signals?: [string[], string[]];
};
export type FlagKind =
  | "early-stop"
  | "missed-milestone"
  | "threshold"
  | "return";
export type EpisodeFlag = {
  kind: FlagKind;
  badge: string;
  reason: string;
  frame: number | null; // null: the recording does not say when it happened
  run?: number; // the run whose rows `frame` counts; the baseline if absent
  signalIndex: number;
  severity: number;
};
export type EpisodeAnalysis = {
  scored: boolean;
  suspiciousScore: number;
  flags: EpisodeFlag[];
};
// A signal's average gap, as a fraction of its own range over both runs.
export const DEFAULT_VIOLATION_THRESHOLD = 0.4;
export const change = (ep: Episode) => ep.runs[1].score - ep.runs[0].score;
export const colors = ["#8cbfff", "#ffaa79"];
export const format = (n: number, precision = 3) =>
  n.toFixed(precision).replace("-", "−");
export const signed = (n: number, precision = 3) =>
  (n > 0 ? "+" : "") + format(n, precision);
export function channels(ep: Episode) {
  if (ep.signals)
    return [
      ...ep.signals[0],
      ...ep.signals[1].map((s) =>
        ep.signals![0].includes(s) ? s + " (action)" : s,
      ),
      "Reward",
    ].map((name, i, arr) => ({ name, col: (i + 1) % arr.length, unit: "" }));
  return [
    "Torso height",
    "Position X",
    "Pitch",
    "Hip",
    "Knee",
    "Ankle",
    "Forward speed",
    "Vertical speed",
    "Pitch velocity",
    "Hip velocity",
    "Knee velocity",
    "Ankle velocity",
    "Hip action",
    "Knee action",
    "Ankle action",
    "Reward",
  ].map((name, i) => ({
    name,
    col: [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 34][i],
    unit: i < 2 ? "m" : i < 6 ? "rad" : i < 8 ? "m/s" : i < 12 ? "rad/s" : "",
  }));
}
export function series(
  ep: Episode,
  col: number,
  warp?: [number[], number[]] | null,
) {
  const [a, b] = ep.runs.map((r) => r.frames);
  // Timeline index i maps to row rowA(i) of A and rowB(i) of B. Raw time spans
  // the longer run (rows past a run's end are absent); an alignment warp spans
  // only its matched samples.
  const rowA = (i: number) => (warp ? warp[0][i] : i);
  const rowB = (i: number) => (warp ? warp[1][i] : i);
  const sharedLen = warp
    ? Math.min(warp[0].length, warp[1].length)
    : Math.min(a.length, b.length);
  const sharedEnd = Math.max(0, sharedLen - 1);
  const end = warp ? sharedEnd : Math.max(a.length, b.length) - 1;
  let peak = 0,
    gap = -1,
    low = Infinity,
    high = -Infinity;
  for (let i = 0; i < sharedLen; i++) {
    const x = a[rowA(i)][col],
      y = b[rowB(i)][col];
    low = Math.min(low, x, y);
    high = Math.max(high, x, y);
    const diff = Math.abs(y - x);
    if (diff > gap) {
      peak = i;
      gap = diff;
    }
  }
  if (!warp) {
    for (const rows of [a, b]) {
      for (let i = sharedEnd + 1; i < rows.length; i++) {
        const v = rows[i][col];
        low = Math.min(low, v);
        high = Math.max(high, v);
      }
    }
  }
  const y = (v: number) =>
    high === low ? 45 : 82 - (74 * (v - low)) / (high - low);
  const x = (i: number) => (end > 0 ? (i / end) * 1000 : 500);
  // Bound SVG size while retaining the selected peak and shared boundary.
  const sampleIndexes = (limit: number) => {
    if (limit <= 0) return [0];
    const count = Math.min(1500, limit);
    return Array.from({ length: count + 1 }, (_, i) =>
      Math.round((i * limit) / count),
    );
  };
  const sharedIndexes = sampleIndexes(sharedEnd);
  if (!sharedIndexes.includes(peak)) sharedIndexes.push(peak);
  sharedIndexes.sort((m, n) => m - n);
  const point = (rows: Frame[], pick: (i: number) => number, i: number) =>
    [x(i).toFixed(2), y(rows[pick(i)][col]).toFixed(2)].join(",");
  const lines = [a, b].map((rows, k) => {
    const pick = k === 0 ? rowA : rowB;
    const runEnd = warp ? sharedEnd : rows.length - 1;
    const indexes = sampleIndexes(runEnd);
    if (runEnd >= peak && !indexes.includes(peak)) indexes.push(peak);
    if (runEnd >= sharedEnd && !indexes.includes(sharedEnd))
      indexes.push(sharedEnd);
    indexes.sort((m, n) => m - n);
    return indexes.map((i) => point(rows, pick, i)).join(" ");
  });
  const sharedPaths = [a, b].map((rows, k) =>
    sharedIndexes.map((i) => point(rows, k === 0 ? rowA : rowB, i)),
  );
  return {
    lines,
    area: [...sharedPaths[0], ...sharedPaths[1].reverse()].join(" "),
    peak,
    gap,
    end,
    sharedEnd,
    low,
    high,
    ticks: ticks(low, high).map((value) => ({ value, y: y(value) })),
  };
}

// Top, middle and bottom of the plotted range; one label for a flat signal.
function ticks(low: number, high: number) {
  if (!Number.isFinite(high - low)) return [];
  return high === low ? [low] : [high, (low + high) / 2, low];
}

export function tickLabel(value: number, span: number) {
  const size = Math.abs(value);
  if (size >= 1e5 || (span > 0 && span < 1e-3))
    return value.toExponential(1).replace(/-/g, "−");
  const digits = Math.ceil(-Math.log10((span || size || 1) / 2)) + 1;
  return format(value, Math.min(4, Math.max(0, digits)));
}

// Samples represent one dt each, including the last shared sample.
export function firstDivergence(
  ep: Episode,
  col: number,
  threshold: number,
  durationMs: number,
  warp?: [number[], number[]] | null,
) {
  const [a, b] = ep.runs.map((run) => run.frames);
  const len = warp
    ? Math.min(warp[0].length, warp[1].length)
    : Math.min(a.length, b.length);
  const required = Math.max(1, Math.ceil(durationMs / (ep.dt * 1000) - 1e-9));
  let count = 0;
  for (let i = 0; i < len; i++) {
    const ra = warp ? warp[0][i] : i;
    const rb = warp ? warp[1][i] : i;
    count = Math.abs(b[rb][col] - a[ra][col]) > threshold ? count + 1 : 0;
    if (count === required) return i + 1 - count;
  }
  return null;
}

// Same rule and numbers as divergences() in policydiff/divergence.py, which the CLI uses.
export const DIVERGENCE_FRACTION = 0.1;
export const DIVERGENCE_HOLD_SECONDS = 0.2;
const DIVERGENCE_NOISE = 1e-6;

export type Divergent = {
  signal: number; // index into channels(ep)
  kind: "state" | "action";
  name: string;
  unit: string;
  step: number;
  gap: number;
  relative: number;
};

// Every state and action signal with a sustained gap, earliest first.
export function divergences(
  ep: Episode,
  warp?: [number[], number[]] | null,
): Divergent[] {
  const [a, b] = ep.runs.map((run) => run.frames);
  const len = warp
    ? Math.min(warp[0].length, warp[1].length)
    : Math.min(a.length, b.length);
  if (len < 2) return [];
  const required = Math.max(
    1,
    Math.ceil(DIVERGENCE_HOLD_SECONDS / ep.dt - 1e-9),
  );
  const states = ep.signals ? ep.signals[0].length : 12;
  const found: Divergent[] = [];
  // The last channel is the reward.
  channels(ep)
    .slice(0, -1)
    .forEach(({ name, col, unit }, signal) => {
      const xs = new Float64Array(len),
        ys = new Float64Array(len);
      let low = Infinity,
        high = -Infinity;
      for (let i = 0; i < len; i++) {
        xs[i] = a[warp ? warp[0][i] : i][col];
        ys[i] = b[warp ? warp[1][i] : i][col];
        low = Math.min(low, xs[i], ys[i]);
        high = Math.max(high, xs[i], ys[i]);
      }
      const span = high - low;
      const size = Math.max(1, Math.abs(low), Math.abs(high));
      if (!Number.isFinite(span) || span <= DIVERGENCE_NOISE * size) return;
      let count = 0,
        gap = 0,
        step = -1;
      for (let i = 0; i < len; i++) {
        const diff = Math.abs(ys[i] - xs[i]);
        if (diff > DIVERGENCE_FRACTION * span) {
          count++;
          gap = Math.max(gap, diff);
          if (count >= required) step = i + 1 - count;
        } else if (step >= 0) break;
        else count = gap = 0;
      }
      if (step < 0) return;
      found.push({
        signal,
        kind: signal < states ? "state" : "action",
        name,
        unit,
        step,
        gap,
        relative: gap / span,
      });
    });
  return found.sort((x, y) => x.step - y.step);
}

export type Bookmark = {
  id: string;
  task?: string;
  seed: number;
  signal: string;
  frame: number;
  note: string;
};

export type ReplayState = {
  index: number;
  signal: number;
  extra: number[];
  frame: number | null;
  bookmarks: Bookmark[];
  warning: string | null;
};

export const episodeKey = (ep: Pick<Episode, "task" | "seed">) =>
  `${encodeURIComponent(ep.task ?? "")}:${ep.seed}`;

// Last replayable frame: playback spans the longer run.
export function playbackEnd(ep: Episode) {
  return Math.max(
    0,
    Math.max(ep.runs[0].frames.length, ep.runs[1].frames.length) - 1,
  );
}

export function findEpisodeIndex(
  episodes: Episode[],
  task: string | undefined,
  seed: number,
) {
  const targetTask = task ?? "";
  const exact = episodes.findIndex(
    (e) => (e.task ?? "") === targetTask && e.seed === seed,
  );
  if (exact !== -1 || task !== undefined) return exact;
  const bySeed = episodes.reduce<number[]>(
    (acc, e, i) => (e.seed === seed ? [...acc, i] : acc),
    [],
  );
  return bySeed.length === 1 ? bySeed[0] : -1;
}

export function findSignalIndex(
  fields: ReturnType<typeof channels>,
  raw: string,
) {
  const byName = fields.findIndex((f) => f.name === raw);
  if (byName !== -1) return byName;
  if (/^\d+$/.test(raw)) {
    const idx = Number(raw);
    if (Number.isInteger(idx) && idx >= 0 && idx < fields.length) return idx;
  }
  return -1;
}

function parseBookmarkEntry(raw: unknown, fallbackIndex: number): Bookmark | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const item = raw as Record<string, unknown>;
  if (typeof item.seed !== "number" || !Number.isInteger(item.seed)) return null;
  if (typeof item.signal !== "string" || !item.signal.trim()) return null;
  if (
    typeof item.frame !== "number" ||
    !Number.isInteger(item.frame) ||
    item.frame < 0
  )
    return null;
  if (item.task !== undefined && typeof item.task !== "string") return null;
  if (item.note !== undefined && typeof item.note !== "string") return null;
  if (
    item.id !== undefined &&
    (typeof item.id !== "string" || !item.id.trim())
  )
    return null;
  const entry: Bookmark = {
    id:
      typeof item.id === "string"
        ? item.id
        : `bm-${item.seed}-${item.frame}-${fallbackIndex}`,
    seed: item.seed,
    signal: item.signal.trim(),
    frame: item.frame,
    note: item.note ?? "",
  };
  if (item.task) entry.task = item.task;
  return entry;
}

const KNOWN_PARAMS = new Set([
  "task",
  "seed",
  "signal",
  "extra",
  "frame",
  "bookmarks",
]);

export function parseFragment(
  rawHash: string,
  episodes: Episode[],
  defaultFor: (ep: Episode) => { signal: number; frame: number | null },
): ReplayState {
  const fallback = defaultFor(episodes[0]);
  const clean = rawHash.startsWith("#") ? rawHash.slice(1) : rawHash;
  if (!clean) {
    return {
      index: 0,
      signal: fallback.signal,
      extra: [],
      frame: fallback.frame,
      bookmarks: [],
      warning: null,
    };
  }

  const issues: string[] = [];
  let params: URLSearchParams;
  try {
    params = new URLSearchParams(clean);
  } catch {
    return {
      index: 0,
      signal: fallback.signal,
      extra: [],
      frame: fallback.frame,
      bookmarks: [],
      warning: "Link could not be read; showing default view.",
    };
  }

  const hasKnownKey = [...params.keys()].some((k) => KNOWN_PARAMS.has(k));
  if (!hasKnownKey) {
    return {
      index: 0,
      signal: fallback.signal,
      extra: [],
      frame: fallback.frame,
      bookmarks: [],
      warning: "Unrecognized link; showing default view.",
    };
  }

  let index = 0;
  const rawTask = params.get("task");
  const rawSeed = params.get("seed");
  if (rawSeed !== null) {
    if (/^-?\d+$/.test(rawSeed.trim())) {
      const seed = Number(rawSeed.trim());
      const found = findEpisodeIndex(episodes, rawTask ?? undefined, seed);
      if (found !== -1) index = found;
      else issues.push("episode not found");
    } else {
      issues.push("invalid seed");
    }
  } else if (rawTask !== null) {
    const found = episodes.findIndex((e) => (e.task ?? "") === rawTask);
    if (found !== -1) index = found;
    else issues.push("task not found");
  }

  const ep = episodes[index];
  const fields = channels(ep);
  const def = defaultFor(ep);
  const end = playbackEnd(ep);

  let signal = Math.min(Math.max(0, def.signal), fields.length - 1);
  const rawSignal = params.get("signal");
  if (rawSignal !== null && rawSignal !== "") {
    const found = findSignalIndex(fields, rawSignal);
    if (found !== -1) signal = found;
    else issues.push("signal reset to default");
  }

  const extra: number[] = [];
  let skippedExtra = 0;
  for (const rawExtra of params.getAll("extra")) {
    const found = findSignalIndex(fields, rawExtra);
    if (found === -1) skippedExtra++;
    else if (found !== signal && !extra.includes(found)) extra.push(found);
  }
  if (skippedExtra > 0) {
    issues.push(
      `skipped ${skippedExtra} unavailable signal${skippedExtra === 1 ? "" : "s"}`,
    );
  }

  let frame: number | null = def.frame;
  const rawFrame = params.get("frame");
  if (rawFrame !== null && rawFrame !== "") {
    const parsed = Number(rawFrame.trim());
    if (!Number.isFinite(parsed)) {
      issues.push("invalid frame");
    } else {
      const rounded = Math.round(parsed);
      if (rounded < 0 || rounded > end) {
        frame = Math.min(end, Math.max(0, rounded));
        issues.push(`frame clamped to ${frame}`);
      } else {
        frame = rounded;
      }
    }
  }

  const bookmarks: Bookmark[] = [];
  const rawBookmarks = params.get("bookmarks");
  if (rawBookmarks !== null && rawBookmarks !== "") {
    try {
      const decoded: unknown = JSON.parse(rawBookmarks);
      if (!Array.isArray(decoded)) {
        issues.push("ignored invalid bookmarks");
      } else {
        let skipped = 0;
        const seen = new Set<string>();
        decoded.forEach((item, i) => {
          const entry = parseBookmarkEntry(item, i);
          if (!entry || seen.has(entry.id)) {
            skipped++;
            return;
          }
          seen.add(entry.id);
          bookmarks.push(entry);
        });
        if (skipped > 0) {
          issues.push(
            `skipped ${skipped} invalid bookmark${skipped === 1 ? "" : "s"}`,
          );
        }
      }
    } catch {
      issues.push("ignored invalid bookmarks");
    }
  }

  return {
    index,
    signal,
    extra,
    frame,
    bookmarks,
    warning: issues.length ? `Link adjusted: ${issues.join(" · ")}.` : null,
  };
}

export function serializeFragment(
  ep: Episode,
  signal: number,
  extra: number[],
  frame: number,
  bookmarks: Bookmark[],
): string {
  const fields = channels(ep);
  const params = new URLSearchParams();
  if (ep.task) params.set("task", ep.task);
  params.set("seed", String(ep.seed));
  const primary = fields[signal];
  if (primary) params.set("signal", primary.name);
  for (const idx of extra) {
    const field = fields[idx];
    if (field && idx !== signal) params.append("extra", field.name);
  }
  params.set("frame", String(frame));
  if (bookmarks.length > 0) {
    params.set(
      "bookmarks",
      JSON.stringify(
        bookmarks.map((b) => {
          const entry: Bookmark = {
            id: b.id,
            seed: b.seed,
            signal: b.signal,
            frame: b.frame,
            note: b.note,
          };
          if (b.task) entry.task = b.task;
          return entry;
        }),
      ),
    );
  }
  return "#" + params.toString();
}

export function bookmarkFragment(b: Bookmark): string {
  const params = new URLSearchParams();
  if (b.task) params.set("task", b.task);
  params.set("seed", String(b.seed));
  params.set("signal", b.signal);
  params.set("frame", String(b.frame));
  return "#" + params.toString();
}

const FAILURE_OUTCOME =
  /fail|terminat|crash|fall|fell|drop|abort|error|colli(sion|ded)|no success/i;
const NEGATED_FAILURE =
  /\b(no|without) (collisions?|falls?|errors?|failures?)\b/gi;
const SUCCESS_OUTCOME = /^\s*success(ful)?(\s+at step \d+)?[\s.!]*$/i;
const MILESTONE_DELAY_SECONDS = 0.5;

export function isScored(ep: Episode): boolean {
  const [a, b] = ep.runs;
  if (a.has_rewards === false || b.has_rewards === false) return false;
  if (a.has_rewards === true && b.has_rewards === true) return true;
  const rewardCol = ep.signals ? 0 : 34;
  let hasAnyFinite = false;
  let hasNonZero = false;
  for (const run of ep.runs) {
    for (const row of run.frames) {
      const value = row[rewardCol];
      if (typeof value === "number" && Number.isFinite(value)) {
        hasAnyFinite = true;
        if (value !== 0) hasNonZero = true;
      }
    }
  }
  if (!hasAnyFinite) return false;
  if (!hasNonZero && a.score === 0 && b.score === 0) return false;
  return true;
}

export type RunStatus = {
  label: string; // the outcome text
  failed: boolean; // the outcome text reports a failure
  early: boolean; // ended before the other run, without reporting success
  row: number | null; // sample to jump to, if the recording says when
  when: string;
};

export function runStatus(ep: Episode, i: number): RunStatus {
  const { outcome, frames } = ep.runs[i];
  const length = frames.length;
  const failed = FAILURE_OUTCOME.test(outcome.replace(NEGATED_FAILURE, ""));
  const early =
    length < ep.runs[1 - i].frames.length && !SUCCESS_OUTCOME.test(outcome);
  // "at step N" counts from 1, as in scan.py and adapters.py: sample N - 1.
  const step = Number(/\bstep (\d+)\b/i.exec(outcome)?.[1]);
  const stated = failed && step >= 1 && step <= length ? step - 1 : null;
  const row = stated ?? (early ? length - 1 : null);
  const at = row === null ? "" : format(row * ep.dt, 2) + " s";
  return {
    label:
      !outcome || outcome === "Recorded" ? "Outcome not recorded" : outcome,
    failed,
    early,
    row,
    when:
      stated !== null
        ? "at " + at
        : early
          ? "recording ended at " + at
          : failed && !/no success/i.test(outcome)
            ? "time not recorded"
            : "",
  };
}

export function analyzeEpisode(
  ep: Episode,
  threshold: number | null = DEFAULT_VIOLATION_THRESHOLD,
): EpisodeAnalysis {
  const [a, b] = ep.runs;
  const scored = isScored(ep);
  const fields = channels(ep);
  const aLen = a.frames.length;
  const bLen = b.frames.length;
  const end = Math.max(0, Math.min(aLen, bLen) - 1);
  const flags: EpisodeFlag[] = [];
  let suspiciousScore = 0;

  // A run that failed or ended early, on either side. Outcomes are not ranked
  // against each other; a candidate-only failure sorts above a shared one,
  // and that above a baseline-only one.
  const status = [runStatus(ep, 0), runStatus(ep, 1)];
  const bad = status.map((s) => s.failed || s.early);
  status.forEach((s, i) => {
    if (!bad[i]) return;
    const run = ep.runs[i];
    const who = i ? "Candidate" : "Baseline";
    const frames = s.early
      ? ` (${run.frames.length} vs ${ep.runs[1 - i].frames.length} frames)`
      : "";
    flags.push({
      kind: "early-stop",
      badge: `${who}: ${s.failed ? run.outcome : "ended early"}`,
      reason: `${who} ${run.name}: ${s.label}${s.when && " · " + s.when}${frames}`,
      frame: s.row,
      run: i,
      signalIndex: 0,
      severity: i ? 100 : 99,
    });
  });
  if (bad[0] || bad[1]) {
    const short = Math.abs(aLen - bLen) / Math.max(aLen, bLen, 1);
    suspiciousScore +=
      (bad[1] ? (bad[0] ? 80 : 100) : 60) + (status[1].early ? short * 50 : 0);
  }

  // Missed or delayed milestones (based on baseline gripper events).
  if (ep.gripperEvents?.length) {
    const baselineEvents = ep.gripperEvents.filter((ev) => ev.run === 0);
    const candidateByLabel = new Map(
      ep.gripperEvents
        .filter((ev) => ev.run === 1)
        .map((ev) => [ev.label, ev]),
    );
    for (const ev of baselineEvents) {
      const resolvedIndex = fields.findIndex((f) => f.col === ev.column);
      const signalIndex =
        resolvedIndex >= 0
          ? resolvedIndex
          : Math.min(Math.max(0, ev.column - 1), Math.max(0, fields.length - 1));
      const frame = Math.min(end, Math.max(0, ev.row));
      const match = candidateByLabel.get(ev.label);
      if (!match) {
        const severity = 120;
        flags.push({
          kind: "missed-milestone",
          badge: `Missed ${ev.label}`,
          reason: `Missed ${ev.label} (baseline at ${format(ev.row * ep.dt, 2)} s)`,
          frame,
          signalIndex,
          severity,
        });
        suspiciousScore += severity;
      } else {
        const delay = (match.row - ev.row) * ep.dt;
        if (delay >= MILESTONE_DELAY_SECONDS - 1e-9) {
          const severity = 60 + Math.min(40, delay * 20);
          flags.push({
            kind: "missed-milestone",
            badge: `Delayed ${ev.label}`,
            reason: `Delayed ${ev.label} (+${format(delay, 2)} s)`,
            frame,
            signalIndex,
            severity,
          });
          suspiciousScore += severity;
        }
      }
    }
  }

  // The signal whose gap, averaged over the shared frames, is the largest share
  // of its own range. A peak alone reaches the full range in most comparisons.
  const shared = Math.min(aLen, bLen);
  if (
    threshold !== null &&
    Number.isFinite(threshold) &&
    threshold >= 0 &&
    shared > 0
  ) {
    let worst: { signalIndex: number; mean: number; first: number } | null =
      null;
    for (let signalIndex = 0; signalIndex < fields.length; signalIndex++) {
      const { name, col } = fields[signalIndex];
      if (name === "Reward") continue;
      let low = Infinity,
        high = -Infinity,
        sum = 0;
      for (let i = 0; i < shared; i++) {
        const x = a.frames[i][col],
          y = b.frames[i][col];
        low = Math.min(low, x, y);
        high = Math.max(high, x, y);
        sum += Math.abs(y - x);
      }
      const span = high - low;
      const size = Math.max(1, Math.abs(low), Math.abs(high));
      if (!Number.isFinite(span) || span <= DIVERGENCE_NOISE * size) continue;
      const mean = sum / shared / span;
      if (mean <= threshold || (worst && mean <= worst.mean)) continue;
      let first = 0;
      while (
        Math.abs(b.frames[first][col] - a.frames[first][col]) <=
        threshold * span
      )
        first++;
      worst = { signalIndex, mean, first };
    }
    if (worst) {
      const name = fields[worst.signalIndex].name;
      const limit = format(100 * threshold, 0);
      const severity =
        50 +
        Math.min(
          40,
          ((worst.mean - threshold) / Math.max(threshold, 1e-6)) * 40,
        );
      flags.push({
        kind: "threshold",
        badge: `Gap > ${limit}% on ${name}`,
        reason: `${name} gap averages ${format(100 * worst.mean, 0)}% of its range (over ${limit}%), first above it at ${format(worst.first * ep.dt, 2)} s`,
        frame: worst.first,
        signalIndex: worst.signalIndex,
        severity,
      });
      suspiciousScore += severity;
    }
  }

  // Return regression (only when both runs are scored).
  if (scored && change(ep) < 0) {
    const drop = a.score - b.score;
    const rewardIdx = fields.findIndex((f) => f.name === "Reward");
    const severity = 40 + Math.min(50, drop);
    flags.push({
      kind: "return",
      badge: `Return ${signed(change(ep), 1)}`,
      reason: `Return dropped ${format(drop, 2)} (${format(a.score, 2)} → ${format(b.score, 2)})`,
      frame: end,
      signalIndex: rewardIdx >= 0 ? rewardIdx : 0,
      severity,
    });
    suspiciousScore += severity;
  }

  flags.sort((x, y) => y.severity - x.severity);
  return { scored, suspiciousScore, flags };
}
