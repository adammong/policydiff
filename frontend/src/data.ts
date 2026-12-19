export type Frame = number[];
export type Run = {
  name: string;
  score: number;
  outcome: string;
  frames: Frame[];
};
export type Episode = {
  gripperEvents?: { row: number; run: number; label: string; column: number }[];
  seed: number;
  task?: string;
  dt: number;
  runs: [Run, Run];
  signals?: [string[], string[]];
};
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
  const len = warp
    ? Math.min(warp[0].length, warp[1].length)
    : Math.min(a.length, b.length);
  const end = Math.max(0, len - 1);
  const rowA = (i: number) => (warp ? warp[0][i] : i);
  const rowB = (i: number) => (warp ? warp[1][i] : i);
  let peak = 0,
    gap = -1,
    low = Infinity,
    high = -Infinity;
  for (let i = 0; i < len; i++) {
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
  const y = (v: number) =>
    high === low ? 45 : 82 - (74 * (v - low)) / (high - low);
  // Bound SVG size while retaining the selected peak.
  const steps = Math.min(1500, end);
  const indexes =
    steps === 0
      ? [0]
      : Array.from({ length: steps + 1 }, (_, i) =>
          Math.round((i * end) / steps),
        );
  if (!indexes.includes(peak)) indexes.push(peak);
  indexes.sort((x, y) => x - y);
  const xCoord = (i: number) =>
    end === 0 ? "500.00" : ((i / end) * 1000).toFixed(2);
  const paths = [a, b].map((rows, k) => {
    const pick = k === 0 ? rowA : rowB;
    return indexes.map((i) =>
      [xCoord(i), y(rows[pick(i)][col]).toFixed(2)].join(","),
    );
  });
  return {
    lines: paths.map((points) => points.join(" ")),
    area: [...paths[0], ...paths[1].reverse()].join(" "),
    peak,
    gap,
    end,
  };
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
