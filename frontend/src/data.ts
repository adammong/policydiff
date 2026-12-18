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
export function series(ep: Episode, col: number) {
  const [a, b] = ep.runs.map((r) => r.frames);
  const end = Math.min(a.length, b.length) - 1;
  let peak = 0,
    gap = -1,
    low = Infinity,
    high = -Infinity;
  for (let i = 0; i <= end; i++) {
    const x = a[i][col],
      y = b[i][col];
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
  const indexes = Array.from({ length: Math.min(1500, end) + 1 }, (_, i) =>
    Math.round((i * end) / Math.min(1500, end)),
  );
  if (!indexes.includes(peak)) indexes.push(peak);
  indexes.sort((x, y) => x - y);
  const paths = [a, b].map((rows) =>
    indexes.map((i) =>
      [((i / end) * 1000).toFixed(2), y(rows[i][col]).toFixed(2)].join(","),
    ),
  );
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
) {
  const [a, b] = ep.runs.map((run) => run.frames);
  const required = Math.max(1, Math.ceil(durationMs / (ep.dt * 1000) - 1e-9));
  let count = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    count = Math.abs(b[i][col] - a[i][col]) > threshold ? count + 1 : 0;
    if (count === required) return i + 1 - count;
  }
  return null;
}
