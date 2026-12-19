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
  const sharedEnd = Math.min(a.length, b.length) - 1;
  const end = Math.max(a.length, b.length) - 1;
  let peak = 0,
    gap = -1,
    low = Infinity,
    high = -Infinity;
  for (let i = 0; i <= sharedEnd; i++) {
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
  for (const rows of [a, b]) {
    for (let i = sharedEnd + 1; i < rows.length; i++) {
      const v = rows[i][col];
      low = Math.min(low, v);
      high = Math.max(high, v);
    }
  }
  const y = (v: number) =>
    high === low ? 45 : 82 - (74 * (v - low)) / (high - low);
  const x = (i: number) => (end > 0 ? (i / end) * 1000 : 0);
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
  const lines = [a, b].map((rows) => {
    const runEnd = rows.length - 1;
    const indexes = sampleIndexes(runEnd);
    if (runEnd >= peak && !indexes.includes(peak)) indexes.push(peak);
    if (runEnd >= sharedEnd && !indexes.includes(sharedEnd))
      indexes.push(sharedEnd);
    indexes.sort((m, n) => m - n);
    return indexes
      .map((i) => [x(i).toFixed(2), y(rows[i][col]).toFixed(2)].join(","))
      .join(" ");
  });
  const sharedPaths = [a, b].map((rows) =>
    sharedIndexes.map((i) =>
      [x(i).toFixed(2), y(rows[i][col]).toFixed(2)].join(","),
    ),
  );
  return {
    lines,
    area: [...sharedPaths[0], ...sharedPaths[1].reverse()].join(" "),
    peak,
    gap,
    end,
    sharedEnd,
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
