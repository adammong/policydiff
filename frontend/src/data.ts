export type Frame = number[];
export type Run = {
  name: string;
  score: number;
  outcome: string;
  frames: Frame[];
  has_rewards?: boolean;
};
export type Episode = {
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
  frame: number;
  signalIndex: number;
  severity: number;
};
export type EpisodeAnalysis = {
  scored: boolean;
  suspiciousScore: number;
  flags: EpisodeFlag[];
};
export const DEFAULT_VIOLATION_THRESHOLD = 0.5;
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

const FAILURE_OUTCOME = /fail|terminat|crash|fall|abort|error|collision/i;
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

  // Early stop: candidate ended shorter than baseline or hit a failure outcome when baseline did not.
  const candidateShorter = bLen < aLen;
  const candidateFailed =
    FAILURE_OUTCOME.test(b.outcome) && !FAILURE_OUTCOME.test(a.outcome);
  if (candidateShorter || candidateFailed) {
    const ratio = aLen > 0 ? Math.max(0, aLen - bLen) / aLen : 0;
    const severity = candidateShorter ? 100 + ratio * 50 : 100;
    const reason = candidateShorter
      ? `Stopped early (${bLen} vs ${aLen} frames, ${format(end * ep.dt, 2)} s)`
      : `${b.name} ${b.outcome.toLowerCase()} at ${format(end * ep.dt, 2)} s`;
    flags.push({
      kind: "early-stop",
      badge: "Early stop",
      reason,
      frame: end,
      signalIndex: 0,
      severity,
    });
    suspiciousScore += severity;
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

  // Signal threshold violation across shared frames and non-reward signals.
  if (
    threshold !== null &&
    Number.isFinite(threshold) &&
    threshold >= 0 &&
    Math.min(aLen, bLen) > 0
  ) {
    let worst: {
      name: string;
      signalIndex: number;
      firstFrame: number;
      peakGap: number;
    } | null = null;
    for (let signalIndex = 0; signalIndex < fields.length; signalIndex++) {
      const field = fields[signalIndex];
      if (field.name === "Reward") continue;
      let firstFrame = -1;
      let peakGap = -1;
      const sharedCount = Math.min(aLen, bLen);
      for (let i = 0; i < sharedCount; i++) {
        const av = a.frames[i][field.col];
        const bv = b.frames[i][field.col];
        if (
          typeof av !== "number" ||
          typeof bv !== "number" ||
          !Number.isFinite(av) ||
          !Number.isFinite(bv)
        ) {
          continue;
        }
        const diff = Math.abs(bv - av);
        if (diff > threshold) {
          if (firstFrame < 0) firstFrame = i;
          if (diff > peakGap) peakGap = diff;
        }
      }
      if (firstFrame >= 0 && (!worst || peakGap > worst.peakGap)) {
        worst = { name: field.name, signalIndex, firstFrame, peakGap };
      }
    }
    if (worst) {
      const severity =
        50 +
        Math.min(
          40,
          ((worst.peakGap - threshold) / Math.max(threshold, 1e-6)) * 10,
        );
      flags.push({
        kind: "threshold",
        badge: `Gap > ${format(threshold, 2)} on ${worst.name}`,
        reason: `Gap ${format(worst.peakGap)} > ${format(threshold)} on ${worst.name} at ${format(worst.firstFrame * ep.dt, 2)} s`,
        frame: worst.firstFrame,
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
