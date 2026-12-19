import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUp,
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
} from "lucide-react";
import {
  bookmarkFragment,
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
  sharedEnd,
  signed,
  type Bookmark,
  type Episode,
} from "./data";
import { Hopper } from "./Hopper";
import "./style.css";

const episodes: Episode[] = JSON.parse(
  document.getElementById("recordings")!.textContent!,
);
episodes.sort((a, b) => change(a) - change(b));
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

type ChartProps = { frame: number; seek: (n: number) => void };
type Field = ReturnType<typeof channels>[number];

function Chart({
  data,
  frame,
  seek,
  label,
}: ChartProps & { data: ReturnType<typeof series>; label: string }) {
  const { end, lines, area } = data;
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
      <div
        className="absolute inset-y-0 w-px bg-gray-300"
        style={{ left: (frame / end) * 100 + "%" }}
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
  remove,
}: ChartProps & { ep: Episode; field: Field; remove: () => void }) {
  const { name, col, unit } = field;
  const data = useMemo(() => series(ep, col), [ep, col]);
  return (
    <>
      <div className="flex items-center gap-2 mt-2">
        <b className="truncate mr-auto">{name}</b>
        <code className="shrink-0">
          Δ{" "}
          {signed(
            ep.runs[1].frames[frame][col] - ep.runs[0].frames[frame][col],
          )}{" "}
          {unit}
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
                ? format(Math.min(b.frame, sharedEnd(targetEp)) * targetEp.dt, 2) + " s"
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

function App() {
  const [initial] = useState(() =>
    parseFragment(window.location.hash, episodes, defaultState),
  );
  const [index, setIndex] = useState(initial.index);
  const ep = episodes[index];
  const [inspect, setInspect] = useState(() => window.innerWidth > 960);
  const [overlay, setOverlay] = useState(false);
  const [reset, setReset] = useState(0);
  const [signal, setSignal] = useState(initial.signal);
  const [position, setPosition] = useState<number | null>(initial.frame);
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>(initial.extra);
  const [bookmarks, setBookmarks] = useState<Bookmark[]>(initial.bookmarks);
  const [notice, setNotice] = useState<string | null>(initial.warning);
  const primary = useMemo(() => series(ep, col), [ep, col]);
  const { peak, end, gap } = primary;
  const frame = Math.min(end, Math.max(0, position ?? peak));
  const frames = ep.runs.map((r) => r.frames[frame]);
  const values = frames.map((f) => f[col]);
  const time = (i: number) => format(i * ep.dt);
  function seek(n: number) {
    play(false);
    setPosition(Math.min(end, Math.max(0, n)));
  }
  function selectSignal(i: number) {
    seek(frame);
    setExtra(extra.map((j) => (j === i ? signal : j)));
    setSignal(i);
  }
  function choose(i: number) {
    setExtra([]);
    setIndex(i);
    const def = defaultState(episodes[i]);
    setSignal(def.signal);
    setPosition(def.frame);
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
    const targetEnd = sharedEnd(targetEp);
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
    if (!playing && frame === end) setPosition(0);
    play(!playing);
  }
  useEffect(() => {
    if (!playing) return;
    let id = 0,
      previous = performance.now(),
      cursor = frame;
    function advance(now: number) {
      cursor += (Math.max(0, now - previous) * speed) / (ep.dt * 1000);
      previous = now;
      setPosition(Math.min(end, Math.floor(cursor)));
      if (cursor >= end) play(false);
      else id = requestAnimationFrame(advance);
    }
    id = requestAnimationFrame(advance);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, ep, end]);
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
      r.frames.length === end + 1 &&
      ep.runs.some((s) => s.frames.length > end + 1),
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
            <div className="flex justify-between px-2 mb-4">
              <b>Episodes</b>
              <span>{episodes.length}</span>
            </div>
            <small className="flex items-center gap-1 px-2 mb-1">
              Return change <ArrowUp size={11} />
            </small>
            {episodes.map((e, i) => (
              <button
                key={episodeKey(e)}
                aria-pressed={i === index}
                onClick={() => choose(i)}
              >
                <div className="truncate">{label(e)}</div>
                <code
                  style={{
                    color:
                      change(e) < 0
                        ? colors[1]
                        : change(e) > 0
                          ? "#83ceb2"
                          : "inherit",
                  }}
                >
                  {signed(change(e), 1)}
                </code>
              </button>
            ))}
          </aside>
        )}
        <div className="flex-1 min-w-0 flex flex-col">
          <nav className="flex items-center gap-2">
            <b className="desktop">{label(ep)}</b>
            <select
              className="mobile"
              aria-label="Episode"
              value={index}
              onChange={(e) => choose(+e.target.value)}
            >
              {episodes.map((e, i) => (
                <option key={i} value={i}>
                  {label(e)}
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
          <div className="workspace flex-1">
            <div className="flex flex-col min-w-0 flex-1">
              <div
                className={"stage relative flex " + (overlay ? "merged" : "")}
              >
                {!ep.signals && (
                  <Hopper frames={frames} overlay={overlay} reset={reset} />
                )}
                {ep.runs.map((r, i) => {
                  const image: unknown = frames[i].at(-1);
                  return (
                    <figure
                      key={i}
                      className="relative flex-1 min-w-0 flex flex-col justify-between pointer-events-none"
                    >
                      <figcaption className="flex items-center gap-2">
                        <i style={{ background: colors[i] }} />
                        <b className="truncate">{r.name}</b>
                        <small className="ml-auto">
                          {i ? "Candidate" : "Baseline"}
                        </small>
                      </figcaption>
                      {ep.signals &&
                        (typeof image === "string" ? (
                          <img
                            className="absolute inset-0 size-full object-contain"
                            alt={r.name}
                            src={"data:image/jpeg;base64," + image}
                          />
                        ) : (
                          <div className="text-center">
                            <span>{name}</span>
                            <div className="text-2xl font-mono">
                              {format(values[i])} {unit}
                            </div>
                          </div>
                        ))}
                      <code>
                        {ep.signals
                          ? format(values[i])
                          : format(frames[i][1]) + " m"}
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
                    Δ {signed(values[1] - values[0])} {unit}
                  </code>
                </div>
                <Chart
                  data={primary}
                  frame={frame}
                  seek={seek}
                  label="Replay frame"
                />
                {extra.map((i) => (
                  <ExtraChart
                    key={i}
                    ep={ep}
                    field={fields[i]}
                    frame={frame}
                    seek={seek}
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
                        {frames.map((f, k) => (
                          <td key={k}>{format(f[field.col])}</td>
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
                {shorter.name} ended at {time(end)} s.{" "}
              </b>
            )}
            Peak {name.toLowerCase()} gap was {format(gap)}
            {unit && " " + unit} at {time(peak)} s.
          </footer>
        </div>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
