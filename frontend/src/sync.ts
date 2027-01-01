import type { Episode } from "./data";

export type SyncMode = "time" | "start" | "milestone" | "phase";

export type MilestoneEvent = {
  row: number;
  high: boolean;
  label: string;
};

export type MilestoneAnchor = {
  label: string;
  rows: [number, number];
  index: number;
};

export type MilestoneInfo = {
  signalCol: number | null;
  signalName: string;
  events: [MilestoneEvent[], MilestoneEvent[]];
  pairs: [MilestoneEvent, MilestoneEvent][];
  starts: [number, number];
};

export type Warp = {
  rows: [number[], number[]];
  label: string;
  description: string;
  wait?: [string[], string[]];
  anchors?: MilestoneAnchor[];
};

const GRIP = /grip|claw|finger/i;
const HOLD_SECONDS = 0.3;
const PARTIAL_FRACTION = 0.25;
const PARTIAL_SECONDS = 1.0;
const ONSET_FRACTION = 0.2;

function roundHalfUp(x: number): number {
  return Math.floor(x + 0.5);
}

function signalColumns(ep: Episode): { states: number[]; commands: number[] } {
  if (!ep.signals) return { states: [], commands: [] };
  const states = ep.signals[0].map((_, i) => i + 1);
  const commands = ep.signals[1].map((_, i) => 1 + states.length + i);
  return { states, commands };
}

function signalName(ep: Episode, col: number): string {
  if (!ep.signals) return "";
  if (col === 0) return "Reward";
  const stateCount = ep.signals[0].length;
  if (col <= stateCount) return ep.signals[0][col - 1];
  return ep.signals[1][col - 1 - stateCount] ?? "";
}

export function resolveMilestoneSignal(ep: Episode): number | null {
  if (!ep.signals) return null;
  const { states, commands } = signalColumns(ep);
  const all = [...states, ...commands];
  return all.find((j) => GRIP.test(signalName(ep, j))) ?? null;
}

export function detectEvents(
  ep: Episode,
  col: number,
  holdSeconds = HOLD_SECONDS,
): [MilestoneEvent[], MilestoneEvent[]] {
  const pooled: number[] = [];
  for (const r of ep.runs) {
    for (const f of r.frames) pooled.push(f[col]);
  }
  if (!pooled.length) return [[], []];
  pooled.sort((a, b) => a - b);
  const q = (p: number) => pooled[roundHalfUp(p * (pooled.length - 1))];
  const lo = q(0.05);
  const hi = q(0.95);
  if (!(hi - lo > 1e-9)) return [[], []];
  const mid = (lo + hi) / 2;
  const band = 0.1 * (hi - lo);
  const hold = Math.max(1, roundHalfUp(holdSeconds / ep.dt));
  const grip = GRIP.test(signalName(ep, col));

  const pastMid = (v: number, up: boolean) => (up ? v > mid + band : v < mid - band);

  // A gripper holding a wide object may never reach the midpoint, so gripper signals also switch
  // after moving 25% of the range from their extreme since the last switch. If the midpoint rule
  // is met within 1 s, its time is used. Mirrors detect() in policydiff/milestones.py.
  const detectRun = (runIndex: number): MilestoneEvent[] => {
    const values = ep.runs[runIndex].frames.map((f) => f[col]);
    if (!values.length) return [];
    const clipped = values.map((v) => Math.min(hi, Math.max(lo, v)));
    const first = values[0] > mid;
    const rows: number[] = [];
    let high = first;
    let run = 0;
    let extreme = clipped[0];
    for (let i = 1; i < values.length; i++) {
      if (grip) extreme = high ? Math.max(extreme, clipped[i]) : Math.min(extreme, clipped[i]);
      const crossed = grip
        ? Math.abs(clipped[i] - extreme) > PARTIAL_FRACTION * (hi - lo)
        : pastMid(values[i], !high);
      run = crossed ? run + 1 : 0;
      if (run >= hold) {
        high = !high;
        run = 0;
        rows.push(i - hold + 1);
        const held = clipped.slice(i - hold + 1, i + 1);
        extreme = high ? Math.max(...held) : Math.min(...held);
      }
    }
    let highCount = 0;
    let lowCount = 0;
    high = first;
    return rows.map((start, k) => {
      high = !high;
      let row = start;
      if (grip) {
        const end = Math.min(
          (rows[k + 1] ?? values.length) - 1,
          start + roundHalfUp(PARTIAL_SECONDS / ep.dt),
          values.length - hold,
        );
        for (let i = start; i <= end; i++) {
          if (values.slice(i, i + hold).every((v) => pastMid(v, high))) {
            row = i;
            break;
          }
        }
      }
      const n = high ? ++highCount : ++lowCount;
      return {
        row,
        high,
        label: `${high ? (grip ? "Open " : "Rise ") : grip ? "Close " : "Fall "}${n}`,
      };
    });
  };

  return [detectRun(0), detectRun(1)];
}

export function pairEvents([a, b]: [
  MilestoneEvent[],
  MilestoneEvent[],
]): [MilestoneEvent, MilestoneEvent][] {
  const pairs: [MilestoneEvent, MilestoneEvent][] = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i].high === b[j].high) pairs.push([a[i++], b[j++]]);
    else if (a[i].row <= b[j].row) i++;
    else j++;
  }
  return pairs;
}

export function stateFeatures(ep: Episode): [number[][], number[][]] | null {
  if (!ep.signals) return null;
  const { states } = signalColumns(ep);
  const stats: [number, number, number][] = [];
  for (const j of states) {
    let sum = 0;
    let count = 0;
    for (const r of ep.runs) {
      for (const f of r.frames) {
        sum += f[j];
        count++;
      }
    }
    if (!count) continue;
    const mean = sum / count;
    let sq = 0;
    for (const r of ep.runs) {
      for (const f of r.frames) {
        const d = f[j] - mean;
        sq += d * d;
      }
    }
    const sd = Math.sqrt(sq / count);
    if (sd > 1e-9) stats.push([j, mean, sd]);
  }
  if (!stats.length) return null;
  const normalize = (runIndex: number) =>
    ep.runs[runIndex].frames.map((f) =>
      stats.map(([j, m, sd]) => (f[j] - m) / sd),
    );
  return [normalize(0), normalize(1)];
}

// First sample where each run leaves its starting pose. Both runs use one
// distance threshold, so runs that start alike get the same onset. It comes from
// the run that moves least, so that a crash in one cannot hide the other's motion.
export function onsets(
  feats: [number[][], number[][]],
  dt: number,
  fraction = ONSET_FRACTION,
  holdSeconds = HOLD_SECONDS,
): [number, number] {
  const distances = feats.map((feat) =>
    feat.map((v) => {
      let sq = 0;
      for (let q = 0; q < v.length; q++) {
        const diff = v[q] - feat[0][q];
        sq += diff * diff;
      }
      return Math.sqrt(sq);
    }),
  );
  const peaks = distances
    .map((d) => d.reduce((a, b) => Math.max(a, b), 0))
    .filter((peak) => peak > 0);
  const limit = peaks.length ? fraction * Math.min(...peaks) : 0;
  const hold = Math.max(1, roundHalfUp(holdSeconds / dt));
  const first = (d: number[]) => {
    for (let i = 0, run = 0; i < d.length; i++) {
      run = d[i] > limit ? run + 1 : 0;
      if (run >= hold) return i - hold + 1;
    }
    return 0;
  };
  return [first(distances[0]), first(distances[1])];
}

export function dtw(A: number[][], B: number[][]): [number[], number[]] {
  let s = 1;
  while (Math.ceil(A.length / s) * Math.ceil(B.length / s) > 4e6) s++;
  const a: number[][] = [];
  const b: number[][] = [];
  for (let i = 0; i < A.length; i += s) a.push(A[i]);
  for (let j = 0; j < B.length; j += s) b.push(B[j]);
  const N = a.length;
  const M = b.length;
  if (!N || !M) return [[], []];
  const D = new Float32Array(N * M);
  const dist = (x: number[], y: number[]) => {
    let d = 0;
    for (let q = 0; q < x.length; q++) {
      const e = x[q] - y[q];
      d += e * e;
    }
    return Math.sqrt(d);
  };
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < M; j++) {
      const prev =
        i && j
          ? Math.min(
              D[(i - 1) * M + j],
              D[i * M + j - 1],
              D[(i - 1) * M + j - 1],
            )
          : i
            ? D[(i - 1) * M]
            : j
              ? D[j - 1]
              : 0;
      D[i * M + j] = dist(a[i], b[j]) + prev;
    }
  }
  const path: [number, number][] = [];
  let i = N - 1;
  let j = M - 1;
  while (i || j) {
    path.push([i, j]);
    if (!i) j--;
    else if (!j) i--;
    else {
      const d = D[(i - 1) * M + j - 1];
      const u = D[(i - 1) * M + j];
      const l = D[i * M + j - 1];
      if (d <= u && d <= l) {
        i--;
        j--;
      } else if (u < l) i--;
      else j--;
    }
  }
  path.push([0, 0]);
  path.reverse();
  const ra: number[] = [];
  const rb: number[] = [];
  for (let p = 0; p < path.length; p++) {
    const [i0, j0] = path[p];
    const [i1, j1] = path[p + 1] ?? [i0 + 1, j0 + 1];
    for (let q = 0; q < s; q++) {
      const x = Math.min(A.length - 1, Math.round((i0 + ((i1 - i0) * q) / s) * s));
      const y = Math.min(B.length - 1, Math.round((j0 + ((j1 - j0) * q) / s) * s));
      if (ra.length && x === ra[ra.length - 1] && y === rb[rb.length - 1])
        continue;
      ra.push(x);
      rb.push(y);
    }
  }
  if (
    ra[ra.length - 1] !== A.length - 1 ||
    rb[rb.length - 1] !== B.length - 1
  ) {
    ra.push(A.length - 1);
    rb.push(B.length - 1);
  }
  return [ra, rb];
}

const milestoneCache = new WeakMap<Episode, MilestoneInfo>();
const warpCache = new WeakMap<Episode, Partial<Record<SyncMode, Warp | null>>>();

export function milestonePairs(ep: Episode): MilestoneInfo {
  const cached = milestoneCache.get(ep);
  if (cached) return cached;
  const col = resolveMilestoneSignal(ep);
  const feat = stateFeatures(ep);
  const starts: [number, number] = feat ? onsets(feat, ep.dt) : [0, 0];
  const info: MilestoneInfo =
    col === null
      ? {
          signalCol: null,
          signalName: "",
          events: [[], []],
          pairs: [],
          starts,
        }
      : (() => {
          const events = detectEvents(ep, col);
          return {
            signalCol: col,
            signalName: signalName(ep, col),
            events,
            pairs: pairEvents(events),
            starts,
          };
        })();
  milestoneCache.set(ep, info);
  return info;
}

export function syncWarp(ep: Episode, mode: SyncMode): Warp | null {
  if (mode === "time" || !ep.signals) return null;
  const lenA = ep.runs[0].frames.length;
  const lenB = ep.runs[1].frames.length;
  if (!lenA || !lenB) return null;

  if (mode === "phase") {
    const feat = stateFeatures(ep);
    if (!feat) return null;
    const rows = dtw(feat[0], feat[1]);
    if (!rows[0].length) return null;
    return {
      rows,
      label: "Phase (DTW)",
      description: "Aligned by dynamic time warping across varying state signals.",
    };
  }

  if (mode === "start") {
    const feat = stateFeatures(ep);
    if (!feat) return null;
    const on = onsets(feat, ep.dt);
    const lead = Math.min(on[0], on[1]);
    const off: [number, number] = [on[0] - lead, on[1] - lead];
    const len = Math.min(lenA - off[0], lenB - off[1]);
    if (len <= 0) return null;
    const ra = Array.from({ length: len }, (_, i) => i + off[0]);
    const rb = Array.from({ length: len }, (_, i) => i + off[1]);
    return {
      rows: [ra, rb],
      label: `Motion start (A ${(on[0] * ep.dt).toFixed(2)} s · B ${(on[1] * ep.dt).toFixed(2)} s)`,
      description: "Leading idle trimmed to match detected motion onset.",
    };
  }

  return milestoneWarp(ep);
}

export function milestoneWarp(ep: Episode): Warp | null {
  const info = milestonePairs(ep);
  if (!info.pairs.length) return null;
  const lenA = ep.runs[0].frames.length;
  const lenB = ep.runs[1].frames.length;
  const preMotion =
    info.pairs[0][0].row < info.starts[0] ||
    info.pairs[0][1].row < info.starts[1];
  const lead = Math.min(info.starts[0], info.starts[1]);
  const startRows: [number, number] = preMotion
    ? [0, 0]
    : [info.starts[0] - lead, info.starts[1] - lead];
  const anchors: MilestoneAnchor[] = [
    { label: "Start", rows: startRows, index: 0 },
  ];
  for (const [a, b] of info.pairs) {
    const prev = anchors[anchors.length - 1].rows;
    if (a.row >= prev[0] && b.row >= prev[1]) {
      anchors.push({ label: a.label, rows: [a.row, b.row], index: 0 });
    }
  }
  const ra: number[] = [];
  const rb: number[] = [];
  const wait: [string[], string[]] = [[], []];
  for (let s = 0; s + 1 < anchors.length; s++) {
    const [a0, b0] = anchors[s].rows;
    const [a1, b1] = anchors[s + 1].rows;
    const L = Math.max(a1 - a0, b1 - b0);
    for (let q = 0; q < L; q++) {
      ra.push(a0 + Math.min(q, a1 - a0));
      rb.push(b0 + Math.min(q, b1 - b0));
      wait[0].push(q >= a1 - a0 ? anchors[s + 1].label : "");
      wait[1].push(q >= b1 - b0 ? anchors[s + 1].label : "");
    }
    anchors[s + 1].index = ra.length;
  }
  const [aL, bL] = anchors[anchors.length - 1].rows;
  const T = Math.min(lenA - aL, lenB - bL);
  for (let q = 0; q < T; q++) {
    ra.push(aL + q);
    rb.push(bL + q);
    wait[0].push("");
    wait[1].push("");
  }
  // Ensure the final paired anchor itself is included when both runs are in range.
  const end = ra.findIndex((r, i) => r >= lenA || rb[i] >= lenB);
  const rowsA = end < 0 ? ra : ra.slice(0, end);
  const rowsB = end < 0 ? rb : rb.slice(0, end);
  if (!rowsA.length) return null;
  const waitA = end < 0 ? wait[0] : wait[0].slice(0, end);
  const waitB = end < 0 ? wait[1] : wait[1].slice(0, end);
  const validAnchors = anchors.filter((a) => a.index < rowsA.length);
  return {
    rows: [rowsA, rowsB],
    label: `Milestones on ${info.signalName} (${info.pairs.length} paired)`,
    description: `Matched ${info.pairs.length} paired ${info.signalName} event${info.pairs.length === 1 ? "" : "s"}.`,
    wait: [waitA, waitB],
    anchors: validAnchors,
  };
}

export function computeWarp(ep: Episode, mode: SyncMode): Warp | null {
  if (mode === "time") return null;
  let cache = warpCache.get(ep);
  if (!cache) {
    cache = {};
    warpCache.set(ep, cache);
  }
  if (mode in cache) return cache[mode] ?? null;
  const warp = syncWarp(ep, mode);
  cache[mode] = warp;
  return warp;
}

export function tlIndex(rows: number[], targetRow: number): number {
  const i = rows.findIndex((r) => r >= targetRow);
  return i < 0 ? Math.max(0, rows.length - 1) : i;
}

// A constant offset preserves playback speed on both sides of a single event.
// Only samples present in both recordings belong to this aligned timeline.
export function eventWarp(
  ep: Episode,
  [a, b]: MilestoneInfo["pairs"][number],
): Warp {
  const lead = Math.min(a.row, b.row);
  const startA = a.row - lead,
    startB = b.row - lead;
  const count = Math.min(
    ep.runs[0].frames.length - startA,
    ep.runs[1].frames.length - startB,
  );
  return {
    label: "Aligned at " + a.label,
    description:
      "The two recordings play at the same rate from a shared event.",
    rows: [
      Array.from({ length: count }, (_, i) => i + startA),
      Array.from({ length: count }, (_, i) => i + startB),
    ],
  };
}
