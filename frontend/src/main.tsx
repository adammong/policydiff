import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  AlertTriangle,
  SquareSplitHorizontal,
  Bookmark as BookmarkIcon,
  Check,
  PanelLeft,
  Layers,
  Link2,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  RotateCcw,
  Columns2,
  LocateFixed,
  Repeat,
  X,
} from "lucide-react";
import {
  bookmarkFragment,
  DEFAULT_VIOLATION_THRESHOLD,
  analyzeEpisode,
  change,
  channels,
  colors,
  episodeKey,
  findEpisodeIndex,
  findSignalIndex,
  format,
  firstDivergence,
  divergences,
  DIVERGENCE_FRACTION,
  DIVERGENCE_HOLD_SECONDS,
  parseFragment,
  serializeFragment,
  series,
  playbackEnd,
  signed,
  runStatus,
  tickLabel,
  type Bookmark,
  type Episode,
  type EpisodeFlag,
} from "./data";
import {
  computeWarp,
  eventWarp,
  type MilestoneInfo,
  milestonePairs,
  tlIndex,
  type SyncMode,
  type Warp,
} from "./sync";
import { Replay3D } from "./Replay3D";
import {
  Header,
  Recordings,
  Inspector,
  WipeHandle,
  EventStrip,
  type View,
} from "./Review";
import "./style.css";

const demo = document.getElementById("root")?.dataset.demo;
const demos = [
  ["demo", "Hopper"],
  ["humanoid", "Unitree G1 · Crowded plaza"],
  ["quadruped", "Unitree Go2 · Obstacle course"],
  ["bimanual", "ALOHA · Cluttered assembly"],
  ["arm", "UR5e · Tracking"],
];
const episodes: Episode[] = JSON.parse(
  document.getElementById("recordings")!.textContent!,
);
episodes.sort(
  (a, b) =>
    analyzeEpisode(b, DEFAULT_VIOLATION_THRESHOLD).suspiciousScore -
      analyzeEpisode(a, DEFAULT_VIOLATION_THRESHOLD).suspiciousScore ||
    change(a) - change(b),
);
const multipleTasks = new Set(episodes.map((e) => e.task)).size > 1;
const label = (ep: Episode) =>
  (multipleTasks ? (ep.task || "Hopper") + " · " : "") + "Seed " + ep.seed;

function firstClose(ep: Episode) {
  return ep.gripperEvents?.find((event) => event.label === "Close 1");
}

function defaultState(ep: Episode) {
  const close = firstClose(ep);
  return {
    signal: (close?.column ?? 1) - 1,
    frame: close?.row ?? { arm: 58 }[demo ?? ""] ?? null,
  };
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall back to execCommand on restricted origins such as file://.
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.readOnly = true;
    area.style.position = "fixed";
    area.style.opacity = "0";
    area.style.pointerEvents = "none";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

function makeBookmarkId() {
  return (
    "bm-" +
    Date.now().toString(36) +
    "-" +
    Math.random().toString(36).slice(2, 6)
  );
}

type ChartProps = {
  frame: number;
  seek: (n: number) => void;
  loopRange: [number, number] | null;
  loopActive: boolean;
};
type Field = ReturnType<typeof channels>[number];

function parseFrameBound(value: string): number | null {
  if (value.trim() === "") return null;
  const n = Number(value);
  return Number.isInteger(n) ? n : null;
}

function Chart({
  data,
  frame,
  seek,
  label,
  highlight,
  loopRange,
  loopActive,
}: ChartProps & {
  data: ReturnType<typeof series>;
  label: string;
  highlight?: [number, number];
}) {
  const { end, sharedEnd, lines, area, low, high, ticks } = data;
  const [hover, setHover] = useState<number | null>(null);
  const pct = (i: number) => (end > 0 ? (i / end) * 100 : 0) + "%";
  const loopBand =
    loopRange && end > 0
      ? {
          left: (loopRange[0] / end) * 100,
          width: ((loopRange[1] - loopRange[0]) / end) * 100,
        }
      : null;
  return (
    <div className="relative chart">
      <div className="y-axis" aria-hidden="true">
        {ticks.map(({ value, y }) => (
          <span key={y} style={{ top: (y / 90) * 100 + "%" }}>
            {tickLabel(value, high - low)}
          </span>
        ))}
      </div>
      <svg
        className="size-full"
        viewBox="0 0 1000 90"
        preserveAspectRatio="none"
        aria-label="Signal comparison"
      >
        <path d="M0 8H1000M0 45H1000M0 82H1000" stroke="#34383e" />
        <polygon fill="#42362f" points={area} />
        {sharedEnd < end && (
          <line
            x1={(sharedEnd / end) * 1000}
            x2={(sharedEnd / end) * 1000}
            y1="0"
            y2="90"
            stroke="#69717a"
            strokeDasharray="4 3"
            vectorEffect="non-scaling-stroke"
          />
        )}
        {lines.map((p, i) => (
          <polyline
            key={i}
            points={p}
            fill="none"
            stroke={colors[i]}
            strokeDasharray={i ? "6 2" : undefined}
            strokeWidth="1.65"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>
      {highlight && (
        <div
          aria-hidden="true"
          className="event-band"
          style={{
            left: pct(Math.min(...highlight)),
            width: pct(Math.abs(highlight[0] - highlight[1])),
          }}
        />
      )}
      {loopBand && (
        <div
          className={"loop-band" + (loopActive ? " active" : "")}
          aria-hidden="true"
          style={{
            left: loopBand.left + "%",
            width: loopBand.width + "%",
          }}
        />
      )}
      <div
        className="playhead absolute inset-y-0 w-px bg-gray-300"
        style={{ left: pct(frame) }}
      />
      {hover !== null && (
        <div
          className="hover-time"
          style={{ left: "clamp(35px," + pct(hover) + ",100% - 35px)" }}
        >
          Frame {hover}
        </div>
      )}
      <input
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setHover(
            Math.round(
              end *
                Math.max(0, Math.min(1, (e.clientX - box.left) / box.width)),
            ),
          );
        }}
        onPointerLeave={() => setHover(null)}
        type="range"
        className="absolute inset-0 size-full opacity-0 cursor-ew-resize"
        aria-label={label}
        min="0"
        max={end}
        value={frame}
        onChange={(e) => seek(+e.target.value)}
      />
    </div>
  );
}

function ExtraChart({
  ep,
  field,
  frame,
  rows,
  warp,
  seek,
  loopRange,
  loopActive,
  remove,
}: ChartProps & {
  ep: Episode;
  field: Field;
  rows: [number, number];
  warp: Warp | null;
  remove: () => void;
}) {
  const { name, col, unit } = field;
  const data = useMemo(
    () => series(ep, col, warp?.rows ?? null),
    [ep, col, warp],
  );
  const a = ep.runs[0].frames[rows[0]]?.[col];
  const b = ep.runs[1].frames[rows[1]]?.[col];
  const shared = a !== undefined && b !== undefined;
  return (
    <>
      <div className="flex items-center gap-2 mt-2">
        <b className="truncate mr-auto">{name}</b>
        <code className="shrink-0">
          {shared ? (
            <>
              Δ {signed(b - a)} {unit}
            </>
          ) : (
            "Δ — (run ended)"
          )}
        </code>
        <button aria-label={"Remove " + name} onClick={remove}>
          ×
        </button>
      </div>
      <Chart
        data={data}
        frame={frame}
        seek={seek}
        label={name + " replay frame"}
        loopRange={loopRange}
        loopActive={loopActive}
      />
    </>
  );
}

function Divergence({
  ep,
  field,
  warp,
  seek,
}: {
  ep: Episode;
  field: Field;
  warp: Warp | null;
  seek: ChartProps["seek"];
}) {
  const [limit, setLimit] = useState("0.1");
  const [duration, setDuration] = useState("100");
  const valid =
    limit !== "" && duration !== "" && +limit >= 0 && +duration >= 0;
  const onset = useMemo(
    () =>
      valid
        ? firstDivergence(ep, field.col, +limit, +duration, warp?.rows ?? null)
        : null,
    [ep, field, limit, duration, valid, warp],
  );
  return (
    <details className="divergence">
      <summary>First divergence</summary>
      <div className="flex flex-wrap gap-2 items-center mt-2">
        <label>
          {field.name} gap &gt;{" "}
          <input
            aria-label="Gap threshold"
            type="number"
            min="0"
            step="any"
            value={limit}
            onChange={(e) => setLimit(e.target.value)}
          />{" "}
          {field.unit}
        </label>
        <label>
          for ≥{" "}
          <input
            aria-label="Duration in milliseconds"
            type="number"
            min="0"
            step="any"
            value={duration}
            onChange={(e) => setDuration(e.target.value)}
          />{" "}
          ms
        </label>
        {onset === null ? (
          <small role="status">
            {valid ? "No sustained gap" : "Enter nonnegative values"}
          </small>
        ) : (
          <button className="box" onClick={() => seek(onset)}>
            {warp
              ? `Jump to A ${format(warp.rows[0][onset] * ep.dt, 2)} s · B ${format(warp.rows[1][onset] * ep.dt, 2)} s`
              : `Jump to ${format(onset * ep.dt)} s`}
          </button>
        )}
      </div>
    </details>
  );
}

function DivergenceList({
  ep,
  signal,
  warp,
  jump,
}: {
  ep: Episode;
  signal: number;
  warp: Warp | null;
  jump: (signal: number, frame: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const entries = useMemo(
    () => (open ? divergences(ep, warp?.rows ?? null) : []),
    [open, ep, warp],
  );
  const unequal =
    !warp && ep.runs[0].frames.length !== ep.runs[1].frames.length;
  const hold = format(DIVERGENCE_HOLD_SECONDS, 1);
  const at = (step: number) =>
    warp
      ? `A ${format(warp.rows[0][step] * ep.dt, 2)} · B ${format(warp.rows[1][step] * ep.dt, 2)} s`
      : `${format(step * ep.dt)} s`;
  return (
    <details
      className="divergence-list"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>All diverging signals</summary>
      {open && (
        <>
          <small>
            Earliest first: gap over {DIVERGENCE_FRACTION * 100}% of the
            signal’s range for {hold} s,{" "}
            {warp ? `on the aligned timeline (${warp.label})` : "in raw time"}.
            Healthy runs drift apart too, and the earliest gap is not
            necessarily the cause.
          </small>
          {entries.length ? (
            <ol aria-label="Diverging signals">
              {entries.map((d) => (
                <li key={d.signal}>
                  <button
                    type="button"
                    aria-current={d.signal === signal || undefined}
                    data-kind={d.kind}
                    data-signal={d.signal}
                    data-step={d.step}
                    data-gap={d.gap}
                    data-relative={d.relative}
                    onClick={() => jump(d.signal, d.step)}
                  >
                    <code>{at(d.step)}</code>
                    <b>{d.name}</b>
                    <small>
                      {d.kind} · gap {Number(d.gap.toPrecision(3))}
                      {d.unit && " " + d.unit} · {format(100 * d.relative, 0)}%
                      of range
                    </small>
                  </button>
                </li>
              ))}
            </ol>
          ) : (
            <small role="status">No signal holds a gap that large.</small>
          )}
          {unequal && (
            <small>
              The runs differ in length. A gap that starts less than {hold} s
              before the shorter run ends is not listed.
            </small>
          )}
        </>
      )}
    </details>
  );
}

function Bookmarks({
  ep,
  field,
  frame,
  bookmarks,
  onAdd,
  onJump,
  onDelete,
}: {
  ep: Episode;
  field: Field;
  frame: number;
  bookmarks: Bookmark[];
  onAdd: (note: string) => void;
  onJump: (bookmark: Bookmark) => void;
  onDelete: (id: string) => void;
}) {
  const [note, setNote] = useState("");
  const [copied, setCopied] = useState<string | null>(null);
  const timer = useRef<number | null>(null);
  useEffect(() => {
    return () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    };
  }, []);
  function flashCopied(key: string) {
    setCopied(key);
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(null), 1800);
  }
  async function handleCopy(key: string, text: string) {
    const ok = await copyText(text);
    flashCopied(ok ? key : "fail:" + key);
  }
  function submit(event: FormEvent) {
    event.preventDefault();
    onAdd(note.trim());
    setNote("");
  }
  const baseUrl = window.location.href.split("#")[0];
  return (
    <details className="bookmarks">
      <summary>
        Bookmarks{bookmarks.length > 0 ? ` (${bookmarks.length})` : ""}
      </summary>
      <div className="mt-2">
        <form
          className="bookmark-form flex flex-wrap items-center gap-2"
          onSubmit={submit}
        >
          <input
            aria-label="Bookmark note"
            type="text"
            placeholder={`Note at ${format(frame * ep.dt, 2)} s`}
            maxLength={240}
            value={note}
            onChange={(e) => setNote(e.target.value)}
          />
          <button type="submit" className="box">
            <BookmarkIcon />
            Add bookmark
          </button>
          <button
            type="button"
            className="box"
            onClick={() => handleCopy("current", window.location.href)}
          >
            {copied === "current" ? <Check /> : <Link2 />}
            {copied === "current"
              ? "Copied"
              : copied === "fail:current"
                ? "Copy failed"
                : "Copy link"}
          </button>
        </form>
        {bookmarks.length === 0 ? (
          <small className="block mt-2">
            No bookmarks yet for {label(ep)} · {field.name}.
          </small>
        ) : (
          <ul className="bookmark-list mt-2">
            {bookmarks.map((b) => {
              const targetIdx = findEpisodeIndex(episodes, b.task, b.seed);
              const targetEp = targetIdx !== -1 ? episodes[targetIdx] : null;
              const targetLabel = targetEp
                ? label(targetEp)
                : (b.task ? b.task + " · " : "") + "Seed " + b.seed;
              const stamp = targetEp
                ? format(
                    Math.min(b.frame, playbackEnd(targetEp)) * targetEp.dt,
                    2,
                  ) + " s"
                : `frame ${b.frame}`;
              return (
                <li key={b.id} className="bookmark-item flex items-start gap-1">
                  <button
                    type="button"
                    className="bookmark-jump flex-1 min-w-0"
                    onClick={() => onJump(b)}
                  >
                    <span className="flex items-center gap-2 w-full min-w-0">
                      <b className="truncate">
                        {targetLabel} · {b.signal}
                      </b>
                      <code className="ml-auto shrink-0">{stamp}</code>
                    </span>
                    {b.note && (
                      <small className="bookmark-note">{b.note}</small>
                    )}
                    {!targetEp && (
                      <small className="bookmark-stale">
                        Episode unavailable
                      </small>
                    )}
                  </button>
                  <button
                    type="button"
                    aria-label={`Copy link for ${b.signal} at ${stamp}`}
                    title="Copy shareable link"
                    onClick={() =>
                      handleCopy(b.id, baseUrl + bookmarkFragment(b))
                    }
                  >
                    {copied === b.id ? <Check /> : <Link2 />}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete bookmark ${b.signal} at ${stamp}`}
                    title="Delete bookmark"
                    onClick={() => onDelete(b.id)}
                  >
                    ×
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </details>
  );
}

const flagTitle = (flag: EpisodeFlag, dt: number) =>
  flag.reason +
  (flag.frame === null
    ? " — opens at the start"
    : ` — jump to ${format(flag.frame * dt, 2)} s`);

type SortMode = "suspicious" | "return";
type FilterMode = "all" | "early-stop" | "missed-milestone" | "threshold";

function App() {
  const [initial] = useState(() =>
    parseFragment(window.location.hash, episodes, defaultState),
  );
  const [index, setIndex] = useState(initial.index);
  const [sortMode, setSortMode] = useState<SortMode>("suspicious");
  const [filterMode, setFilterMode] = useState<FilterMode>("all");
  const [thresholdText, setThresholdText] = useState(
    String(100 * DEFAULT_VIOLATION_THRESHOLD),
  );
  const parsedThreshold =
    thresholdText !== "" &&
    Number.isFinite(+thresholdText) &&
    +thresholdText >= 0
      ? +thresholdText / 100
      : null;
  const analyses = useMemo(
    () => episodes.map((e) => analyzeEpisode(e, parsedThreshold)),
    [parsedThreshold],
  );
  const visibleEntries = useMemo(() => {
    const entries = episodes
      .map((e, origIndex) => ({
        ep: e,
        origIndex,
        analysis: analyses[origIndex],
      }))
      .filter(({ analysis }) =>
        filterMode === "all"
          ? true
          : analysis.flags.some((flag) => flag.kind === filterMode),
      );
    entries.sort((x, y) => {
      if (sortMode === "return") {
        if (x.analysis.scored !== y.analysis.scored)
          return x.analysis.scored ? -1 : 1;
        if (x.analysis.scored)
          return change(x.ep) - change(y.ep) || x.origIndex - y.origIndex;
      }
      return (
        y.analysis.suspiciousScore - x.analysis.suspiciousScore ||
        change(x.ep) - change(y.ep) ||
        x.origIndex - y.origIndex
      );
    });
    return entries;
  }, [analyses, filterMode, sortMode]);
  const ep = episodes[index];
  const currentAnalysis = analyses[index];
  const [view, setView] = useState<View>("compare");
  const [navigatorOpen, setNavigatorOpen] = useState(true);
  const [showLoop, setShowLoop] = useState(false);
  const [wipe, setWipe] = useState(false);
  const [cut, setCut] = useState(50);
  const [cameraRatio, setCameraRatio] = useState(4 / 3);
  const [selectedRow, setSelectedRow] = useState<number | null>(initial.frame);
  const [aligned, setAligned] = useState(false);
  const [overlay, setOverlay] = useState(false);
  const [reset, setReset] = useState(0);
  const [signal, setSignal] = useState(initial.signal);
  const [position, setPosition] = useState<number | null>(initial.frame);
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [loopStartInput, setLoopStartInput] = useState("");
  const [loopEndInput, setLoopEndInput] = useState("");
  const [loopActive, setLoopActive] = useState(false);
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>(initial.extra);
  const [bookmarks, setBookmarks] = useState<Bookmark[]>(initial.bookmarks);
  const [notice, setNotice] = useState<string | null>(initial.warning);
  const [sync, setSync] = useState<SyncMode>("time");
  const msInfo = useMemo(() => (ep.signals ? milestonePairs(ep) : null), [ep]);
  const hasMilestones = !!msInfo?.pairs.length;
  const selectedPair =
    msInfo?.pairs.find(([a]) => a.row === selectedRow) ??
    msInfo?.pairs.find(([a]) => a.label === "Close 1") ??
    msInfo?.pairs[0];
  const warp = useMemo(
    () =>
      aligned && selectedPair
        ? eventWarp(ep, selectedPair)
        : ep.signals
          ? computeWarp(ep, sync)
          : null,
    [ep, sync, aligned, selectedPair],
  );
  const primary = useMemo(
    () => series(ep, col, warp?.rows ?? null),
    [ep, col, warp],
  );
  const { peak, end, sharedEnd, gap } = primary;
  const frame = Math.min(end, Math.max(0, position ?? peak));
  // Rows of A and B at this timeline index. In raw time a row past a run's
  // last frame means that run has ended.
  const rowA = warp ? warp.rows[0][frame] : frame;
  const rowB = warp ? warp.rows[1][frame] : frame;
  const rows: [number, number] = [rowA, rowB];
  const rawFrames = ep.runs.map((r, i) => r.frames[rows[i]]);
  const cameras = useMemo(
    () =>
      !!ep.signals &&
      ep.runs.every((r) => r.frames.some((f) => typeof f.at(-1) === "string")),
    [ep],
  );
  const canWipe =
    cameras && rawFrames.every((f) => typeof f?.at(-1) === "string");
  const wiping = wipe && canWipe;
  const ended = rawFrames.map((f) => f === undefined);
  const hopperFrames = ep.runs.map(
    (r, i) => r.frames[Math.min(rows[i], r.frames.length - 1)],
  );
  const values = rawFrames.map((f) => (f ? f[col] : undefined));
  const shared =
    frame <= sharedEnd && values[0] !== undefined && values[1] !== undefined;
  const frameRef = useRef(frame);
  frameRef.current = frame;
  const parsedLoopStart = parseFrameBound(loopStartInput);
  const parsedLoopEnd = parseFrameBound(loopEndInput);
  const hasLoopBounds =
    loopStartInput.trim() !== "" || loopEndInput.trim() !== "";
  const loopValid =
    parsedLoopStart !== null &&
    parsedLoopEnd !== null &&
    parsedLoopStart >= 0 &&
    parsedLoopEnd <= end &&
    parsedLoopStart < parsedLoopEnd;
  const loopRange: [number, number] | null = loopValid
    ? [parsedLoopStart, parsedLoopEnd]
    : null;
  const loopStart = loopActive && loopRange ? loopRange[0] : null;
  const loopEnd = loopActive && loopRange ? loopRange[1] : null;
  const loopInvalidMessage = !hasLoopBounds
    ? null
    : loopStartInput.trim() === "" || loopEndInput.trim() === ""
      ? "Set both loop bounds"
      : parsedLoopStart === null || parsedLoopEnd === null
        ? "Use whole frame numbers"
        : parsedLoopStart < 0 || parsedLoopEnd > end
          ? `Bounds must be 0–${end}`
          : parsedLoopStart >= parsedLoopEnd
            ? "Start must be < end"
            : null;
  const time = (i: number) => format(i * ep.dt);
  function updateLoopBounds(nextStart: string, nextEnd: string) {
    setLoopStartInput(nextStart);
    setLoopEndInput(nextEnd);
    const s = parseFrameBound(nextStart);
    const e = parseFrameBound(nextEnd);
    if (s === null || e === null || s < 0 || e > end || s >= e) {
      setLoopActive(false);
    }
  }
  function clearLoop() {
    setLoopStartInput("");
    setLoopEndInput("");
    setLoopActive(false);
  }
  function toggleLoop() {
    if (!loopValid) return;
    setLoopActive(!loopActive);
  }
  function seek(n: number) {
    play(false);
    setPosition(Math.min(end, Math.max(0, n)));
  }
  function focusEvent(pair: MilestoneInfo["pairs"][number], align: boolean) {
    const [a, b] = pair;
    setSelectedRow(a.row);
    setAligned(align);
    setSync("time");
    selectSignal(msInfo!.signalCol! - 1);
    setPosition(align ? Math.min(a.row, b.row) : a.row);
  }
  function resetReview() {
    setSelectedRow(null);
    setAligned(false);
    setWipe(false);
    setCut(50);
    setOverlay(false);
  }
  function openRecording(i: number, row: number) {
    resetReview();
    setIndex(i);
    setExtra([]);
    play(false);
    setView("compare");
    setSync("time");
    clearLoop();
    setPosition(row);
    setSelectedRow(row);
    setSignal(defaultState(episodes[i]).signal);
  }
  function changeSync(next: SyncMode) {
    setAligned(false);
    play(false);
    if (next === "milestone" && !hasMilestones) return;
    const nextWarp = ep.signals ? computeWarp(ep, next) : null;
    setSync(next);
    if (nextWarp) {
      const anchor =
        next === "milestone"
          ? nextWarp.anchors?.find(
              (a) => a.label !== "Start" && a.rows[0] === rowA,
            )
          : undefined;
      setPosition(anchor ? anchor.index : tlIndex(nextWarp.rows[0], rowA));
    } else {
      const rawEnd =
        Math.min(ep.runs[0].frames.length, ep.runs[1].frames.length) - 1;
      setPosition(Math.min(rowA, Math.max(0, rawEnd)));
    }
  }
  function selectSignal(i: number) {
    seek(frame);
    setExtra(extra.map((j) => (j === i ? signal : j)));
    setSignal(i);
  }
  function resetLoopFor(nextEp: Episode) {
    const newEnd = playbackEnd(nextEp);
    if (
      (hasLoopBounds || loopActive) &&
      (parsedLoopStart === null ||
        parsedLoopEnd === null ||
        parsedLoopStart < 0 ||
        parsedLoopEnd > newEnd ||
        parsedLoopStart >= parsedLoopEnd)
    ) {
      clearLoop();
    }
  }
  // Keep the current alignment on the next episode when it is available there.
  function syncFor(nextEp: Episode): SyncMode {
    return nextEp.signals &&
      (sync !== "milestone" || milestonePairs(nextEp).pairs.length > 0)
      ? sync
      : "time";
  }
  // Map a raw row of one run onto the timeline of the given alignment.
  function timelineIndex(
    nextEp: Episode,
    nextSync: SyncMode,
    run: number,
    row: number,
    label?: string,
  ) {
    const nextWarp = nextEp.signals ? computeWarp(nextEp, nextSync) : null;
    if (!nextWarp) return Math.min(playbackEnd(nextEp), Math.max(0, row));
    const anchor =
      label && nextSync === "milestone"
        ? nextWarp.anchors?.find((a) => a.label === label)
        : undefined;
    return anchor ? anchor.index : tlIndex(nextWarp.rows[run], row);
  }
  function jumpToFlag(i: number, flag: EpisodeFlag) {
    const target = episodes[i];
    resetLoopFor(target);
    const nextSync = syncFor(target);
    const targetFields = channels(target);
    const sigIdx = Math.min(
      Math.max(0, flag.signalIndex),
      Math.max(0, targetFields.length - 1),
    );
    setExtra([]);
    setIndex(i);
    setSync(nextSync);
    setSignal(sigIdx);
    // Without a recorded time, start at the beginning rather than guess one.
    setPosition(
      flag.frame === null
        ? 0
        : timelineIndex(target, nextSync, flag.run ?? 0, flag.frame),
    );
    play(false);
    resetReview();
  }
  function choose(i: number) {
    const target = episodes[i];
    resetLoopFor(target);
    const nextSync = syncFor(target);
    const close = firstClose(target);
    const targetAnalysis = analyses[i];
    const behavioral = targetAnalysis.flags.find(
      (f) => f.kind === "missed-milestone" || f.kind === "early-stop",
    );
    if (behavioral) {
      jumpToFlag(i, behavioral);
      return;
    }
    if (close) {
      setExtra([]);
      setIndex(i);
      setSync(nextSync);
      setSignal(close.column - 1);
      setPosition(
        timelineIndex(target, nextSync, close.run, close.row, close.label),
      );
      play(false);
      resetReview();
      return;
    }
    if (target.signals) {
      const thresholdFlag = targetAnalysis.flags.find(
        (f) => f.kind === "threshold",
      );
      if (thresholdFlag) {
        jumpToFlag(i, thresholdFlag);
        return;
      }
    }
    setExtra([]);
    setIndex(i);
    setSync(nextSync);
    setSignal(0);
    setPosition(null);
    play(false);
    resetReview();
  }
  function addBookmark(note: string) {
    const entry: Bookmark = {
      id: makeBookmarkId(),
      seed: ep.seed,
      signal: name,
      // Bookmarks and links store A's raw row so they survive alignment changes.
      frame: rowA,
      note,
    };
    if (ep.task) entry.task = ep.task;
    setBookmarks((prev) => [...prev, entry]);
  }
  function jumpToBookmark(b: Bookmark) {
    play(false);
    const targetIdx = findEpisodeIndex(episodes, b.task, b.seed);
    if (targetIdx === -1) {
      setNotice("Bookmark episode is not available in this recording.");
      return;
    }
    const targetEp = episodes[targetIdx];
    const targetFields = channels(targetEp);
    const targetEnd = playbackEnd(targetEp);
    const def = defaultState(targetEp);
    const warnings: string[] = [];
    let targetSignal = findSignalIndex(targetFields, b.signal);
    if (targetSignal === -1) {
      targetSignal = Math.min(Math.max(0, def.signal), targetFields.length - 1);
      warnings.push("signal unavailable, showing default");
    }
    const targetFrame = Math.min(targetEnd, Math.max(0, b.frame));
    if (targetFrame !== b.frame) {
      warnings.push(`frame clamped to ${targetFrame}`);
    }
    const nextSync = syncFor(targetEp);
    if (targetIdx !== index) {
      resetLoopFor(targetEp);
      setIndex(targetIdx);
      setSync(nextSync);
      setExtra([]);
      resetReview();
    } else {
      setExtra((prev) => prev.filter((j) => j !== targetSignal));
    }
    setSignal(targetSignal);
    setPosition(
      targetIdx === index && warp
        ? tlIndex(warp.rows[0], targetFrame)
        : timelineIndex(targetEp, nextSync, 0, targetFrame),
    );
    setNotice(
      warnings.length ? `Bookmark adjusted: ${warnings.join(" · ")}.` : null,
    );
  }
  function deleteBookmark(id: string) {
    setBookmarks((prev) => prev.filter((b) => b.id !== id));
  }
  useEffect(() => {
    const nextHash = serializeFragment(ep, signal, extra, rowA, bookmarks);
    if (window.location.hash !== nextHash) {
      try {
        history.replaceState(null, "", nextHash);
      } catch {
        // Ignore restricted history API contexts.
      }
    }
  }, [ep, signal, extra, rowA, bookmarks]);
  useEffect(() => {
    function onHashChange() {
      const parsed = parseFragment(
        window.location.hash,
        episodes,
        defaultState,
      );
      play(false);
      resetReview();
      setSync("time");
      setIndex(parsed.index);
      setSignal(parsed.signal);
      setExtra(parsed.extra);
      setPosition(parsed.frame);
      setBookmarks(parsed.bookmarks);
      setNotice(parsed.warning);
    }
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);
  function toggle() {
    if (!playing) {
      if (loopActive && loopRange) {
        if (frame < loopRange[0] || frame >= loopRange[1]) {
          setPosition(loopRange[0]);
        }
      } else if (frame === end) {
        setPosition(0);
      }
    }
    play(!playing);
  }
  useEffect(() => {
    if (!playing) return;
    const looping = loopStart !== null && loopEnd !== null;
    let id = 0,
      previous = performance.now(),
      cursor = frameRef.current;
    if (looping && (cursor < loopStart || cursor >= loopEnd)) {
      cursor = loopStart;
      setPosition(loopStart);
    }
    function advance(now: number) {
      cursor += (Math.max(0, now - previous) * speed) / (ep.dt * 1000);
      previous = now;
      if (looping) {
        const span = loopEnd - loopStart + 1;
        if (cursor >= loopEnd + 1) {
          cursor = loopStart + ((cursor - loopStart) % span);
        }
        setPosition(Math.min(loopEnd, Math.max(loopStart, Math.floor(cursor))));
        id = requestAnimationFrame(advance);
        return;
      }
      setPosition(Math.min(end, Math.floor(cursor)));
      if (cursor >= end) play(false);
      else id = requestAnimationFrame(advance);
    }
    id = requestAnimationFrame(advance);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, ep, end, loopStart, loopEnd]);
  useEffect(() => {
    function press(event: KeyboardEvent) {
      if (view === "recordings" || event.defaultPrevented) return;
      // Leave browser shortcuts such as Alt+Left alone.
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target instanceof Element ? event.target : null;
      // Text fields, selects and other sliders keep their keys. A chart's
      // slider is the timeline itself.
      const field = target?.closest("input,select,textarea,[contenteditable]");
      if (field && !field.closest(".chart")) return;
      if (event.key === " ") {
        // Space activates a focused control.
        if (target?.closest("button,a,summary,[role=button]")) return;
        toggle();
      }
      else if (event.key === "ArrowLeft") seek(frame - 1);
      else if (event.key === "ArrowRight") seek(frame + 1);
      else return;
      event.preventDefault();
    }
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  });
  const shorter = warp
    ? null
    : ep.runs.find(
        (r) =>
          r.frames.length === sharedEnd + 1 &&
          ep.runs.some((s) => s.frames.length > sharedEnd + 1),
      );
  return (
    <div className="viewer">
      <Header
        ep={ep}
        view={view}
        setView={(next) => {
          if (next === "recordings") play(false);
          setView(next);
        }}
      />
      {view === "recordings" && (
        <Recordings episodes={episodes} open={openRecording} />
      )}
      <div className="flex flex-1 min-w-0" hidden={view === "recordings"}>
        {episodes.length > 1 && navigatorOpen && (
          <aside>
            <div className="flex justify-between items-center px-2 mb-2">
              <b>Failure navigator</b>
              <span>
                {filterMode === "all"
                  ? episodes.length
                  : `${visibleEntries.length}/${episodes.length}`}
              </span>
            </div>
            <div className="nav-controls px-2 mb-3">
              <label className="nav-control">
                <span>Sort</span>
                <select
                  aria-label="Sort episodes"
                  value={sortMode}
                  onChange={(e) => setSortMode(e.target.value as SortMode)}
                >
                  <option value="suspicious">Suspicious</option>
                  <option value="return">Return change</option>
                </select>
              </label>
              <label className="nav-control">
                <span>Filter</span>
                <select
                  aria-label="Filter episodes"
                  value={filterMode}
                  onChange={(e) => setFilterMode(e.target.value as FilterMode)}
                >
                  <option value="all">All</option>
                  <option value="early-stop">Failures and early stops</option>
                  <option value="missed-milestone">Missed milestones</option>
                  <option value="threshold">Large average gaps</option>
                </select>
              </label>
              <label className="nav-control">
                <span>Avg gap %</span>
                <input
                  aria-label="Violation threshold"
                  title="Flags a signal whose average gap exceeds this share of its own range"
                  type="number"
                  min="0"
                  step="any"
                  value={thresholdText}
                  onChange={(e) => setThresholdText(e.target.value)}
                />
              </label>
            </div>
            {visibleEntries.length === 0 ? (
              <small className="block px-2 py-3">No matching episodes</small>
            ) : (
              visibleEntries.map(({ ep: e, origIndex: i, analysis }) => (
                <div
                  key={i}
                  className="episode-item"
                  data-selected={i === index ? "true" : undefined}
                >
                  <button aria-pressed={i === index} onClick={() => choose(i)}>
                    <div className="truncate">{label(e)}</div>
                    <code
                      className="shrink-0"
                      style={{
                        color: !analysis.scored
                          ? "var(--muted)"
                          : change(e) < 0
                            ? colors[1]
                            : change(e) > 0
                              ? "#83ceb2"
                              : "inherit",
                      }}
                    >
                      {analysis.scored ? signed(change(e), 1) : "Unscored"}
                    </code>
                  </button>
                  {(analysis.flags.length > 0 || !analysis.scored) && (
                    <div className="flag-list">
                      {!analysis.scored && analysis.flags.length === 0 && (
                        <span className="flag-chip flag-unscored">
                          Unscored
                        </span>
                      )}
                      {analysis.flags.map((flag, fi) => (
                        <a
                          key={fi}
                          role="button"
                          tabIndex={0}
                          className={`flag-chip flag-${flag.kind}`}
                          title={flagTitle(flag, e.dt)}
                          onClick={(ev) => {
                            ev.preventDefault();
                            jumpToFlag(i, flag);
                          }}
                          onKeyDown={(ev) => {
                            if (ev.key === "Enter" || ev.key === " ") {
                              ev.preventDefault();
                              jumpToFlag(i, flag);
                            }
                          }}
                        >
                          {flag.badge}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}
          </aside>
        )}
        <div className="flex-1 min-w-0 flex flex-col">
          <nav className="flex items-center gap-2">
            {episodes.length > 1 && (
              <button
                className="desktop"
                aria-label="Toggle failure navigator"
                aria-expanded={navigatorOpen}
                onClick={() => setNavigatorOpen(!navigatorOpen)}
              >
                <PanelLeft />
              </button>
            )}
            {demo ? (
              <h1>
                <select
                  aria-label="Demo"
                  value={demo}
                  onChange={(e) => location.assign("?demo=" + e.target.value)}
                >
                  {demos.map(([id, title]) => (
                    <option key={id} value={id}>
                      {title}
                    </option>
                  ))}
                </select>
              </h1>
            ) : (
              <h1>{ep.task || "Hopper"}</h1>
            )}
            <span className="desktop">Seed {ep.seed}</span>
            <select
              className="mobile"
              aria-label="Episode"
              value={
                visibleEntries.some((entry) => entry.origIndex === index)
                  ? index
                  : ""
              }
              onChange={(e) => {
                if (e.target.value !== "") choose(+e.target.value);
              }}
            >
              {!visibleEntries.some((entry) => entry.origIndex === index) && (
                <option disabled value="">
                  {visibleEntries.length === 0
                    ? "No matches"
                    : "Select episode"}
                </option>
              )}
              {visibleEntries.map(({ ep: e, origIndex: i, analysis }) => (
                <option key={i} value={i}>
                  {label(e)}
                  {!analysis.scored ? " · Unscored" : ""}
                  {analysis.flags[0] ? ` · ${analysis.flags[0].badge}` : ""}
                </option>
              ))}
            </select>

            {ep.gripperEvents?.length ? (
              <select
                className="events"
                aria-label="Gripper events"
                value=""
                onChange={(e) => {
                  const event = ep.gripperEvents![Number(e.target.value)];
                  const pair = msInfo?.pairs.find(
                    (p) => p[event.run].row === event.row,
                  );
                  setSelectedRow(pair?.[0].row ?? null);
                  selectSignal(event.column - 1);
                  if (aligned) {
                    setAligned(false);
                    setPosition(event.row);
                  } else
                    seek(
                      warp
                        ? tlIndex(warp.rows[event.run], event.row)
                        : event.row,
                    );
                }}
              >
                <option disabled value="">
                  Gripper events
                </option>
                {ep.gripperEvents.map((event, i) => (
                  <option key={i} value={i}>
                    {ep.runs[event.run].name} · {event.label} ·{" "}
                    {format(ep.dt * event.row, 2)} s
                  </option>
                ))}
              </select>
            ) : null}
            {ep.signals && (
              <select
                className="sync"
                aria-label="Alignment"
                title={
                  warp?.description ?? "Compare runs on raw wall-clock time"
                }
                value={aligned ? "event" : sync}
                onChange={(e) => changeSync(e.target.value as SyncMode)}
              >
                {aligned && (
                  <option value="event" disabled>
                    Event aligned
                  </option>
                )}
                <option value="time">Raw time</option>
                <option value="start">Motion start</option>
                <option
                  value="milestone"
                  disabled={!hasMilestones}
                  title={
                    hasMilestones
                      ? `Align on paired ${msInfo!.signalName} milestones`
                      : "No paired gripper or milestone events found"
                  }
                >
                  Milestones{!hasMilestones ? " (none)" : ""}
                </option>
                <option value="phase">Phase (DTW)</option>
              </select>
            )}
            <div className="ml-auto" />
            {document.getElementById("root")?.hasAttribute("data-classic") && (
              <a
                href={demo ? "classic.html?demo=" + demo : "/classic"}
                aria-label="Classic viewer"
              >
                Classic<span className="wide"> viewer ↗</span>
              </a>
            )}
            {(!ep.signals || ep.model) && (
              <>
                <button
                  title="Reset camera"
                  onClick={() => setReset(reset + 1)}
                >
                  <RotateCcw />
                  <div className="wide">Reset view</div>
                </button>
                <button
                  onClick={() => setOverlay(!overlay)}
                  aria-pressed={overlay}
                >
                  {overlay ? (
                    <>
                      <Columns2 />
                      Split
                    </>
                  ) : (
                    <>
                      <Layers />
                      Overlay
                    </>
                  )}
                </button>
              </>
            )}
            {cameras && (
              <div className="seg">
                <button aria-pressed={!wiping} onClick={() => setWipe(false)}>
                  <Columns2 />
                  Split
                </button>
                <button
                  disabled={!canWipe}
                  aria-pressed={wiping}
                  onClick={() => setWipe(true)}
                >
                  <SquareSplitHorizontal />
                  Wipe
                </button>
              </div>
            )}
          </nav>
          {notice && (
            <div className="notice flex items-center gap-2" role="status">
              <AlertTriangle size={14} />
              <span className="flex-1 min-w-0">{notice}</span>
              <button
                type="button"
                aria-label="Dismiss notice"
                onClick={() => setNotice(null)}
              >
                ×
              </button>
            </div>
          )}
          {episodes.length > 1 && (
            <details className="mobile navigator-mobile">
              <summary>
                Failure navigator ·{" "}
                {currentAnalysis.flags.length > 0
                  ? `${currentAnalysis.flags.length} flag${currentAnalysis.flags.length === 1 ? "" : "s"}`
                  : currentAnalysis.scored
                    ? "Clean"
                    : "Unscored"}
              </summary>
              <div className="nav-mobile-body">
                <div className="nav-mobile-controls">
                  <label className="nav-control">
                    <span>Sort</span>
                    <select
                      aria-label="Mobile sort episodes"
                      value={sortMode}
                      onChange={(e) => setSortMode(e.target.value as SortMode)}
                    >
                      <option value="suspicious">Suspicious</option>
                      <option value="return">Return change</option>
                    </select>
                  </label>
                  <label className="nav-control">
                    <span>Filter</span>
                    <select
                      aria-label="Mobile filter episodes"
                      value={filterMode}
                      onChange={(e) =>
                        setFilterMode(e.target.value as FilterMode)
                      }
                    >
                      <option value="all">All</option>
                      <option value="early-stop">Failures and early stops</option>
                      <option value="missed-milestone">
                        Missed milestones
                      </option>
                      <option value="threshold">Large average gaps</option>
                    </select>
                  </label>
                  <label className="nav-control">
                    <span>Avg gap %</span>
                    <input
                      aria-label="Mobile violation threshold"
                      title="Flags a signal whose average gap exceeds this share of its own range"
                      type="number"
                      min="0"
                      step="any"
                      value={thresholdText}
                      onChange={(e) => setThresholdText(e.target.value)}
                    />
                  </label>
                </div>
                {currentAnalysis.flags.length > 0 && (
                  <div className="flag-list">
                    {currentAnalysis.flags.map((flag, fi) => (
                      <a
                        key={fi}
                        role="button"
                        tabIndex={0}
                        className={`flag-chip flag-${flag.kind}`}
                        title={flagTitle(flag, ep.dt)}
                        onClick={(ev) => {
                          ev.preventDefault();
                          jumpToFlag(index, flag);
                        }}
                        onKeyDown={(ev) => {
                          if (ev.key === "Enter" || ev.key === " ") {
                            ev.preventDefault();
                            jumpToFlag(index, flag);
                          }
                        }}
                      >
                        {flag.badge}
                      </a>
                    ))}
                  </div>
                )}
              </div>
            </details>
          )}
          <div className="workspace flex-1">
            <div className="flex flex-col min-w-0 flex-1">
              <div
                className={
                  "stage relative flex " +
                  (overlay ? "merged" : "") +
                  (cameras ? " cameras" : "") +
                  (wiping ? " wiping" : "")
                }
                style={
                  wiping
                    ? {
                        gridTemplateColumns: `min(100%, calc(var(--camera-height) * ${cameraRatio}))`,
                      }
                    : undefined
                }
              >
                {(!ep.signals || ep.model) && (
                  <Replay3D
                    episode={ep}
                    model={ep.model}
                    poses={ep.runs.map(
                      (run, i) =>
                        run.motion?.poses[
                          Math.min(rows[i], run.frames.length - 1)
                        ],
                    )}
                    frames={hopperFrames}
                    ended={ended}
                    overlay={overlay}
                    reset={reset}
                  />
                )}
                {ep.runs.map((r, i) => {
                  const row = rawFrames[i];
                  const val = values[i];
                  const isEnded = ended[i];
                  const endedAt = format((r.frames.length - 1) * ep.dt, 2);
                  const image: unknown = row ? row.at(-1) : undefined;
                  const waitLabel = warp?.wait?.[i][frame];
                  const status = runStatus(ep, i);
                  return (
                    <figure
                      key={i}
                      style={
                        wiping
                          ? {
                              aspectRatio: String(cameraRatio),
                              clipPath:
                                i === 1
                                  ? "inset(0 0 0 " + cut + "%)"
                                  : undefined,
                            }
                          : undefined
                      }
                      className={
                        "relative flex-1 min-w-0 flex flex-col justify-between pointer-events-none" +
                        (isEnded ? " ended" : "")
                      }
                    >
                      <figcaption className="flex items-center gap-2">
                        <i style={{ background: colors[i] }} />
                        <b className="truncate">{r.name}</b>
                        {isEnded ? (
                          <span className="ended-badge ml-auto">
                            Ended at {endedAt} s
                          </span>
                        ) : warp || cameras ? (
                          <span className="clock ml-auto font-mono">
                            {format(rows[i] * ep.dt, 2)} s
                          </span>
                        ) : (
                          <small className="ml-auto">
                            {i ? "Candidate" : "Baseline"}
                          </small>
                        )}
                        <span
                          className={
                            "run-outcome" +
                            (status.failed || status.early ? " failed" : "")
                          }
                        >
                          {status.label}
                          {status.when && " · " + status.when}
                        </span>
                      </figcaption>
                      {ep.signals &&
                        !ep.model &&
                        (isEnded ? (
                          <div className="text-center">
                            <span>{name}</span>
                            <div className="text-2xl font-mono">—</div>
                            <small>Ended at {endedAt} s</small>
                          </div>
                        ) : typeof image === "string" ? (
                          <img
                            className="absolute inset-0 size-full object-contain"
                            alt={r.name}
                            onLoad={
                              i === 0
                                ? (e) => {
                                    const image = e.currentTarget;
                                    if (image.naturalHeight)
                                      setCameraRatio(
                                        image.naturalWidth /
                                          image.naturalHeight,
                                      );
                                  }
                                : undefined
                            }
                            src={"data:image/jpeg;base64," + image}
                          />
                        ) : (
                          <div className="text-center">
                            <span>{name}</span>
                            <div className="text-2xl font-mono">
                              {format(val!)} {unit}
                            </div>
                          </div>
                        ))}
                      {(!cameras || waitLabel || isEnded) && (
                        <code>
                          {isEnded
                            ? "—"
                            : ep.signals
                              ? format(val!) +
                                (waitLabel ? ` · Waiting at ${waitLabel}` : "")
                              : format(row![1]) + " m"}
                        </code>
                      )}
                    </figure>
                  );
                })}
                {wiping && <WipeHandle cut={cut} setCut={setCut} />}
              </div>
              <div className="tools flex items-center gap-1">
                <button
                  aria-label="Previous frame"
                  disabled={!frame}
                  onClick={() => seek(frame - 1)}
                >
                  <SkipBack />
                </button>
                <button
                  className="play"
                  aria-label={playing ? "Pause" : "Play"}
                  onClick={toggle}
                >
                  {playing ? <Pause /> : <Play />}
                </button>
                <button
                  aria-label="Next frame"
                  disabled={frame === end}
                  onClick={() => seek(frame + 1)}
                >
                  <SkipForward />
                </button>
                {warp ? (
                  <code className="ml-1 clocks" aria-label="Aligned clocks">
                    A: {format(rowA * ep.dt, 2)} s · B:{" "}
                    {format(rowB * ep.dt, 2)} s
                  </code>
                ) : (
                  <code className="ml-1">
                    {time(frame)} s
                    <span className="wide"> / {time(end)} s</span>
                  </code>
                )}
                <select
                  className="ml-auto"
                  aria-label="Playback speed"
                  value={speed}
                  onChange={(e) => setSpeed(+e.target.value)}
                >
                  {[0.25, 0.5, 1, 2].map((x) => (
                    <option key={x} value={x}>
                      {x}×
                    </option>
                  ))}
                </select>
                <button
                  className="loop-settings"
                  aria-label="Loop settings"
                  aria-expanded={showLoop}
                  title="Loop settings"
                  onClick={() => setShowLoop(!showLoop)}
                >
                  <Repeat />
                  {loopActive ? "Looping" : null}
                </button>
                <button className="peak" onClick={() => seek(peak)}>
                  <LocateFixed />
                  Peak gap
                </button>
              </div>
              <div
                hidden={!showLoop}
                className="loop-bar flex flex-wrap items-center gap-2"
                role="group"
                aria-label="Loop interval"
              >
                <button
                  type="button"
                  className="box"
                  aria-pressed={loopActive}
                  disabled={!loopValid}
                  onClick={toggleLoop}
                >
                  <Repeat />
                  Loop
                </button>
                <div className="loop-field">
                  <label htmlFor="loop-start">Start</label>
                  <input
                    id="loop-start"
                    aria-label="Loop start"
                    type="number"
                    min="0"
                    max={end}
                    step="1"
                    placeholder="0"
                    value={loopStartInput}
                    onChange={(e) =>
                      updateLoopBounds(e.target.value, loopEndInput)
                    }
                  />
                  <button
                    type="button"
                    className="loop-set"
                    aria-label="Set loop start"
                    title={`Set loop start to frame ${frame}`}
                    onClick={() =>
                      updateLoopBounds(String(frame), loopEndInput)
                    }
                  >
                    Set
                  </button>
                </div>
                <div className="loop-field">
                  <label htmlFor="loop-end">End</label>
                  <input
                    id="loop-end"
                    aria-label="Loop end"
                    type="number"
                    min="0"
                    max={end}
                    step="1"
                    placeholder={String(end)}
                    value={loopEndInput}
                    onChange={(e) =>
                      updateLoopBounds(loopStartInput, e.target.value)
                    }
                  />
                  <button
                    type="button"
                    className="loop-set"
                    aria-label="Set loop end"
                    title={`Set loop end to frame ${frame}`}
                    onClick={() =>
                      updateLoopBounds(loopStartInput, String(frame))
                    }
                  >
                    Set
                  </button>
                </div>
                <button
                  type="button"
                  aria-label="Clear loop"
                  title="Clear loop interval"
                  disabled={!hasLoopBounds && !loopActive}
                  onClick={clearLoop}
                >
                  <X />
                  Clear
                </button>
                {loopRange && (
                  <code className="loop-meta">
                    {time(loopRange[0])}–{time(loopRange[1])} s
                  </code>
                )}
                {loopInvalidMessage && (
                  <small className="loop-error" role="status">
                    {loopInvalidMessage}
                  </small>
                )}
              </div>
              <section>
                <div className="flex items-center justify-between mb-2">
                  <select
                    aria-label="Signal"
                    value={signal}
                    onChange={(e) => {
                      selectSignal(+e.target.value);
                    }}
                  >
                    {fields.map((f, i) => (
                      <option value={i} key={i}>
                        {f.name}
                      </option>
                    ))}
                  </select>
                  <div className="readings">
                    {values.map((v, k) => (
                      <span key={k}>
                        <i style={{ background: colors[k] }} />
                        <span className="run-name">{ep.runs[k].name}</span>
                        {v === undefined ? "—" : format(v, 2)}
                      </span>
                    ))}
                    <code>
                      {shared ? (
                        <>
                          Δ {signed(values[1]! - values[0]!)} {unit}
                        </>
                      ) : (
                        "Δ — (run ended)"
                      )}
                    </code>
                  </div>
                </div>
                <Chart
                  data={primary}
                  frame={frame}
                  seek={seek}
                  label="Replay frame"
                  highlight={
                    !warp && selectedPair && col === msInfo?.signalCol
                      ? [selectedPair[0].row, selectedPair[1].row]
                      : undefined
                  }
                  loopRange={loopRange}
                  loopActive={loopActive}
                />
                {extra.map((i) => (
                  <ExtraChart
                    key={i}
                    ep={ep}
                    field={fields[i]}
                    frame={frame}
                    rows={rows}
                    warp={warp}
                    seek={seek}
                    loopRange={loopRange}
                    loopActive={loopActive}
                    remove={() => setExtra(extra.filter((j) => j !== i))}
                  />
                ))}
                <div className="flex justify-between mt-1 ticks">
                  {[0, 1, 2, 3, 4].map((i) => {
                    const t = Math.round((i * end) / 4);
                    return (
                      <small
                        className={"font-mono" + (i % 2 ? " mid-tick" : "")}
                        key={i}
                      >
                        {warp
                          ? `${format(warp.rows[0][t] * ep.dt, 2)}/${format(warp.rows[1][t] * ep.dt, 2)} s`
                          : `${format((i * end * ep.dt) / 4, 2)} s`}
                      </small>
                    );
                  })}
                </div>
                {selectedPair && msInfo && (
                  <EventStrip
                    ep={ep}
                    pairs={msInfo.pairs}
                    selected={selectedPair}
                    aligned={aligned}
                    jump={focusEvent}
                  />
                )}
                <div className="flex flex-wrap items-start justify-between gap-2 mt-3">
                  <select
                    className="box rounded px-2 py-1"
                    aria-label="Add signal"
                    value=""
                    disabled={extra.length === fields.length - 1}
                    onChange={(e) => setExtra([...extra, +e.target.value])}
                  >
                    <option disabled value="">
                      + Add signal
                    </option>
                    {fields.map(
                      (f, i) =>
                        i !== signal &&
                        !extra.includes(i) && (
                          <option key={i} value={i}>
                            {f.name}
                          </option>
                        ),
                    )}
                  </select>
                  <Bookmarks
                    ep={ep}
                    field={fields[signal]}
                    frame={frame}
                    bookmarks={bookmarks}
                    onAdd={addBookmark}
                    onJump={jumpToBookmark}
                    onDelete={deleteBookmark}
                  />
                  <Divergence
                    ep={ep}
                    field={fields[signal]}
                    warp={warp}
                    seek={seek}
                  />
                  <DivergenceList
                    ep={ep}
                    signal={signal}
                    warp={warp}
                    jump={(i, n) => {
                      selectSignal(i);
                      seek(n);
                    }}
                  />
                </div>
              </section>
            </div>
            {view === "analyze" && (
              <Inspector
                ep={ep}
                fields={fields}
                frameLabel={
                  warp
                    ? `Aligned ${frame} · A ${rowA} · B ${rowB}`
                    : `Frame ${frame}`
                }
                signal={signal}
                rows={rows}
                selectSignal={selectSignal}
              />
            )}
          </div>
          <footer>
            {warp ? (
              <>
                <b>{warp.label}. </b>
                Peak {name.toLowerCase()} gap over {end + 1} matched samples was{" "}
                {format(gap)}
                {unit && " " + unit} at A{" "}
                {format(warp.rows[0][peak] * ep.dt, 2)} s · B{" "}
                {format(warp.rows[1][peak] * ep.dt, 2)} s.
              </>
            ) : (
              <>
                {shorter && (
                  <b>
                    {shorter.name} ended at {format(sharedEnd * ep.dt, 2)} s
                    (shared samples 0–{sharedEnd}).{" "}
                  </b>
                )}
                Peak {name.toLowerCase()} gap was {format(gap)}
                {unit && " " + unit} at {time(peak)} s
                {shorter ? " (over shared samples)." : "."}
              </>
            )}
          </footer>
        </div>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
