import { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  GitCompare,
  Layers,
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
  DEFAULT_VIOLATION_THRESHOLD,
  analyzeEpisode,
  change,
  channels,
  colors,
  format,
  firstDivergence,
  series,
  signed,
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

type SortMode = "suspicious" | "return";
type FilterMode = "all" | "early-stop" | "missed-milestone" | "threshold";

function App() {
  const [index, setIndex] = useState(0);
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
  const [signal, setSignal] = useState((firstClose(ep)?.column ?? 1) - 1);
  const [position, setPosition] = useState<number | null>(
    firstClose(ep)?.row ?? null,
  );
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>([]);
  const primary = useMemo(() => series(ep, col), [ep, col]);
  const { peak, end, gap } = primary;
  const frame = position ?? peak;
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
  function jumpToFlag(i: number, flag: EpisodeFlag) {
    const target = episodes[i];
    const targetEnd = Math.max(
      0,
      Math.min(target.runs[0].frames.length, target.runs[1].frames.length) - 1,
    );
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
