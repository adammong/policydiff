import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  AlertTriangle,
  ArrowRight,
  Bookmark as BookmarkIcon,
  Check,
  GitCompare,
  Layers,
  Link2,
  PanelRight,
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
  parseFragment,
  serializeFragment,
  series,
  playbackEnd,
  signed,
  type Bookmark,
  type Episode,
  type EpisodeFlag,
} from "./data";
import { Hopper } from "./Hopper";
import "./style.css";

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
    frame: close?.row ?? null,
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
  loopRange,
  loopActive,
}: ChartProps & { data: ReturnType<typeof series>; label: string }) {
  const { end, sharedEnd, lines, area } = data;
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
      <svg
        className="size-full"
        viewBox="0 0 1000 90"
        preserveAspectRatio="none"
        aria-label="Signal comparison"
      >
        <path d="M0 10H1000M0 45H1000M0 80H1000" stroke="#34383e" />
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
            strokeWidth="1.65"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>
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
        className="absolute inset-y-0 w-px bg-gray-300"
        style={{ left: pct(frame) }}
      />
      <input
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
  seek,
  loopRange,
  loopActive,
  remove,
}: ChartProps & { ep: Episode; field: Field; remove: () => void }) {
  const { name, col, unit } = field;
  const data = useMemo(() => series(ep, col), [ep, col]);
  const a = ep.runs[0].frames[frame]?.[col];
  const b = ep.runs[1].frames[frame]?.[col];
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
  seek,
}: {
  ep: Episode;
  field: Field;
  seek: ChartProps["seek"];
}) {
  const [limit, setLimit] = useState("0.1");
  const [duration, setDuration] = useState("100");
  const valid =
    limit !== "" && duration !== "" && +limit >= 0 && +duration >= 0;
  const onset = useMemo(
    () => (valid ? firstDivergence(ep, field.col, +limit, +duration) : null),
    [ep, field, limit, duration, valid],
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
            Jump to {format(onset * ep.dt)} s
          </button>
        )}
      </div>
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
        <form className="bookmark-form flex flex-wrap items-center gap-2" onSubmit={submit}>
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
                ? format(Math.min(b.frame, playbackEnd(targetEp)) * targetEp.dt, 2) + " s"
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
                    {b.note && <small className="bookmark-note">{b.note}</small>}
                    {!targetEp && (
                      <small className="bookmark-stale">Episode unavailable</small>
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
    String(DEFAULT_VIOLATION_THRESHOLD),
  );
  const parsedThreshold =
    thresholdText !== "" &&
    Number.isFinite(+thresholdText) &&
    +thresholdText >= 0
      ? +thresholdText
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
  const [inspect, setInspect] = useState(() => window.innerWidth > 960);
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
  const primary = useMemo(() => series(ep, col), [ep, col]);
  const { peak, end, sharedEnd, gap } = primary;
  const frame = Math.min(end, Math.max(0, position ?? peak));
  const rawFrames = ep.runs.map((r) => r.frames[frame]);
  const ended = ep.runs.map((r) => frame >= r.frames.length);
  const hopperFrames = ep.runs.map(
    (r) => r.frames[Math.min(frame, r.frames.length - 1)],
  );
  const values = rawFrames.map((f) => (f ? f[col] : undefined));
  const shared = frame <= sharedEnd && values[0] !== undefined && values[1] !== undefined;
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
  function jumpToFlag(i: number, flag: EpisodeFlag) {
    const target = episodes[i];
    resetLoopFor(target);
    const targetEnd = playbackEnd(target);
    const targetFields = channels(target);
    const sigIdx = Math.min(
      Math.max(0, flag.signalIndex),
      Math.max(0, targetFields.length - 1),
    );
    setExtra([]);
    setIndex(i);
    setSignal(sigIdx);
    setPosition(Math.min(targetEnd, Math.max(0, flag.frame)));
    play(false);
    setOverlay(false);
  }
  function choose(i: number) {
    const target = episodes[i];
    resetLoopFor(target);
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
      setSignal(close.column - 1);
      setPosition(close.row);
      play(false);
      setOverlay(false);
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
    setSignal(0);
    setPosition(null);
    play(false);
    setOverlay(false);
  }
  function addBookmark(note: string) {
    const entry: Bookmark = {
      id: makeBookmarkId(),
      seed: ep.seed,
      signal: name,
      frame,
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
    if (targetIdx !== index) {
      setIndex(targetIdx);
      setExtra([]);
      setOverlay(false);
    } else {
      setExtra((prev) => prev.filter((j) => j !== targetSignal));
    }
    setSignal(targetSignal);
    setPosition(targetFrame);
    setNotice(warnings.length ? `Bookmark adjusted: ${warnings.join(" · ")}.` : null);
  }
  function deleteBookmark(id: string) {
    setBookmarks((prev) => prev.filter((b) => b.id !== id));
  }
  useEffect(() => {
    const nextHash = serializeFragment(ep, signal, extra, frame, bookmarks);
    if (window.location.hash !== nextHash) {
      try {
        history.replaceState(null, "", nextHash);
      } catch {
        // Ignore restricted history API contexts.
      }
    }
  }, [ep, signal, extra, frame, bookmarks]);
  useEffect(() => {
    function onHashChange() {
      const parsed = parseFragment(window.location.hash, episodes, defaultState);
      play(false);
      setOverlay(false);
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
        setPosition(
          Math.min(loopEnd, Math.max(loopStart, Math.floor(cursor))),
        );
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
      if (
        event.target instanceof HTMLElement &&
        event.target.closest("input,button,select")
      )
        return;
      if (event.key === " ") toggle();
      else if (event.key === "ArrowLeft") seek(frame - 1);
      else if (event.key === "ArrowRight") seek(frame + 1);
      else return;
      event.preventDefault();
    }
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  });
  const shorter = ep.runs.find(
    (r) =>
      r.frames.length === sharedEnd + 1 &&
      ep.runs.some((s) => s.frames.length > sharedEnd + 1),
  );
  return (
    <div className="viewer">
      <header className="flex items-center gap-3">
        <GitCompare size={19} />
        <strong>PolicyDiff</strong>
        <span>/</span>
        <b className="truncate">{ep.task || "Hopper"}</b>
        <div className="ml-auto flex items-center gap-2 min-w-0">
          <span className="wide">Baseline</span>
          <b className="truncate">{ep.runs[0].name}</b>
          <ArrowRight />
          <span className="wide">Candidate</span>
          <b className="truncate">{ep.runs[1].name}</b>
        </div>
      </header>
      <div className="flex flex-1 min-w-0">
        {episodes.length > 1 && (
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
                  <option value="early-stop">Early stops</option>
                  <option value="missed-milestone">Missed milestones</option>
                  <option value="threshold">Threshold violations</option>
                </select>
              </label>
              <label className="nav-control">
                <span>Threshold</span>
                <input
                  aria-label="Violation threshold"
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
                          title={`${flag.reason} — jump to ${format(flag.frame * e.dt, 2)} s`}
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
            <b className="desktop">{label(ep)}</b>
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
                  {visibleEntries.length === 0 ? "No matches" : "Select episode"}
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
            <span className="wide">
              {ep.signals ? "Recording" : "/　MuJoCo 3D"}
            </span>
            {ep.gripperEvents?.length ? (
              <select
                className="events"
                aria-label="Gripper events"
                value=""
                onChange={(e) => {
                  const event = ep.gripperEvents![Number(e.target.value)];
                  selectSignal(event.column - 1);
                  seek(event.row);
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
            <div className="ml-auto" />
            {document.getElementById("root")?.hasAttribute("data-classic") && (
              <a href="/classic" aria-label="Classic viewer">
                Classic<span className="wide"> viewer ↗</span>
              </a>
            )}
            {!ep.signals && (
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
            <button
              className="box"
              onClick={() => setInspect(!inspect)}
              aria-expanded={inspect}
            >
              <PanelRight />
              Inspect
            </button>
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
                      <option value="early-stop">Early stops</option>
                      <option value="missed-milestone">
                        Missed milestones
                      </option>
                      <option value="threshold">Threshold violations</option>
                    </select>
                  </label>
                  <label className="nav-control">
                    <span>Threshold</span>
                    <input
                      aria-label="Mobile violation threshold"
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
                className={"stage relative flex " + (overlay ? "merged" : "")}
              >
                {!ep.signals && (
                  <Hopper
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
                  return (
                    <figure
                      key={i}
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
                        ) : (
                          <small className="ml-auto">
                            {i ? "Candidate" : "Baseline"}
                          </small>
                        )}
                      </figcaption>
                      {ep.signals &&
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
                      <code>
                        {isEnded
                          ? "—"
                          : ep.signals
                            ? format(val!)
                            : format(row![1]) + " m"}
                      </code>
                    </figure>
                  );
                })}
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
                <code className="ml-1">
                  {time(frame)} s<span className="wide"> / {time(end)} s</span>
                </code>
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
                <button className="box" onClick={() => seek(peak)}>
                  <LocateFixed />
                  Peak gap
                </button>
              </div>
              <div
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
                <Chart
                  data={primary}
                  frame={frame}
                  seek={seek}
                  label="Replay frame"
                  loopRange={loopRange}
                  loopActive={loopActive}
                />
                {extra.map((i) => (
                  <ExtraChart
                    key={i}
                    ep={ep}
                    field={fields[i]}
                    frame={frame}
                    seek={seek}
                    loopRange={loopRange}
                    loopActive={loopActive}
                    remove={() => setExtra(extra.filter((j) => j !== i))}
                  />
                ))}
                <div className="flex justify-between mt-1">
                  {[0, 1, 2, 3, 4].map((i) => (
                    <small className="font-mono" key={i}>
                      {format((i * end * ep.dt) / 4, 2)} s
                    </small>
                  ))}
                </div>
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
                  <Divergence ep={ep} field={fields[signal]} seek={seek} />
                </div>
              </section>
            </div>
            {inspect && (
              <div className="inspector">
                <b>Frame {frame}</b>
                <table>
                  <thead>
                    <tr>
                      <th>Signal</th>
                      {ep.runs.map((r, i) => (
                        <th key={i} title={r.name} style={{ color: colors[i] }}>
                          {r.name}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {fields.map((field, i) => (
                      <tr key={i} className={signal === i ? "selected" : ""}>
                        <td>
                          <button
                            onClick={() => {
                              selectSignal(i);
                            }}
                          >
                            {field.name}
                          </button>
                        </td>
                        {rawFrames.map((f, k) => (
                          <td key={k} className={f ? "" : "ended"}>
                            {f ? format(f[field.col]) : "—"}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          <footer>
            {shorter && (
              <b>
                {shorter.name} ended at {format(sharedEnd * ep.dt, 2)} s
                (shared samples 0–{sharedEnd}).{" "}
              </b>
            )}
            Peak {name.toLowerCase()} gap was {format(gap)}
            {unit && " " + unit} at {time(peak)} s
            {shorter ? " (over shared samples)." : "."}
          </footer>
        </div>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
