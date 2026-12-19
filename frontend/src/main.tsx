import { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  ArrowUp,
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
  change,
  channels,
  colors,
  format,
  firstDivergence,
  series,
  signed,
  type Episode,
} from "./data";
import {
  computeWarp,
  milestonePairs,
  tlIndex,
  type SyncMode,
  type Warp,
} from "./sync";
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
        style={{ left: (end > 0 ? (frame / end) * 100 : 0) + "%" }}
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
  rows,
  warp,
  seek,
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
  return (
    <>
      <div className="flex items-center gap-2 mt-2">
        <b className="truncate mr-auto">{name}</b>
        <code className="shrink-0">
          Δ{" "}
          {signed(
            ep.runs[1].frames[rows[1]][col] - ep.runs[0].frames[rows[0]][col],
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

function App() {
  const [index, setIndex] = useState(0);
  const ep = episodes[index];
  const [inspect, setInspect] = useState(() => window.innerWidth > 960);
  const [overlay, setOverlay] = useState(false);
  const [reset, setReset] = useState(0);
  const [signal, setSignal] = useState((firstClose(ep)?.column ?? 1) - 1);
  const [position, setPosition] = useState<number | null>(
    firstClose(ep)?.row ?? null,
  );
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [sync, setSync] = useState<SyncMode>("time");
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>([]);
  const msInfo = useMemo(
    () => (ep.signals ? milestonePairs(ep) : null),
    [ep],
  );
  const hasMilestones = !!msInfo?.pairs.length;
  const warp = useMemo(
    () => (ep.signals ? computeWarp(ep, sync) : null),
    [ep, sync],
  );
  const primary = useMemo(
    () => series(ep, col, warp?.rows ?? null),
    [ep, col, warp],
  );
  const { peak, end, gap } = primary;
  const frame = Math.min(position ?? peak, end);
  const rowA = warp ? warp.rows[0][frame] : frame;
  const rowB = warp ? warp.rows[1][frame] : frame;
  const rows: [number, number] = [rowA, rowB];
  const frames = [ep.runs[0].frames[rowA], ep.runs[1].frames[rowB]];
  const values = frames.map((f) => f[col]);
  const time = (i: number) => format(i * ep.dt);
  function seek(n: number) {
    play(false);
    setPosition(Math.min(end, Math.max(0, n)));
  }
  function changeSync(next: SyncMode) {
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
  function choose(i: number) {
    const nextEp = episodes[i];
    const nextSync: SyncMode =
      nextEp.signals &&
      (sync !== "milestone" || milestonePairs(nextEp).pairs.length > 0)
        ? sync
        : "time";
    setExtra([]);
    setIndex(i);
    setSync(nextSync);
    const close = firstClose(nextEp);
    setSignal((close?.column ?? 1) - 1);
    if (close) {
      const nextWarp = nextEp.signals ? computeWarp(nextEp, nextSync) : null;
      if (nextWarp) {
        const anchor =
          nextSync === "milestone"
            ? nextWarp.anchors?.find((a) => a.label === close.label)
            : undefined;
        setPosition(
          anchor ? anchor.index : tlIndex(nextWarp.rows[close.run], close.row),
        );
      } else {
        setPosition(close.row);
      }
    } else {
      setPosition(null);
    }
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
  const shorter = warp
    ? null
    : ep.runs.find(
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
                key={i}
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
                  seek(warp ? tlIndex(warp.rows[event.run], event.row) : event.row);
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
                title={warp?.description ?? "Compare runs on raw wall-clock time"}
                value={sync}
                onChange={(e) => changeSync(e.target.value as SyncMode)}
              >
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
                  const waitLabel = warp?.wait?.[i][frame];
                  return (
                    <figure
                      key={i}
                      className="relative flex-1 min-w-0 flex flex-col justify-between pointer-events-none"
                    >
                      <figcaption className="flex items-center gap-2">
                        <i style={{ background: colors[i] }} />
                        <b className="truncate">{r.name}</b>
                        {warp ? (
                          <span className="clock ml-auto font-mono">
                            {format(rows[i] * ep.dt, 2)} s
                          </span>
                        ) : (
                          <small className="ml-auto">
                            {i ? "Candidate" : "Baseline"}
                          </small>
                        )}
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
                          ? format(values[i]) +
                            (waitLabel ? ` · Waiting at ${waitLabel}` : "")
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
                {warp ? (
                  <code className="ml-1 clocks" aria-label="Aligned clocks">
                    A: {format(rowA * ep.dt, 2)} s · B:{" "}
                    {format(rowB * ep.dt, 2)} s
                  </code>
                ) : (
                  <code className="ml-1">
                    {time(frame)} s<span className="wide"> / {time(end)} s</span>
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
                    rows={rows}
                    warp={warp}
                    seek={seek}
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
                  <Divergence
                    ep={ep}
                    field={fields[signal]}
                    warp={warp}
                    seek={seek}
                  />
                </div>
              </section>
            </div>
            {inspect && (
              <div className="inspector">
                <b>
                  {warp
                    ? `Aligned ${frame} · A ${rowA} · B ${rowB}`
                    : `Frame ${frame}`}
                </b>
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
            {warp ? (
              <>
                <b>{warp.label}. </b>
                Peak {name.toLowerCase()} gap over {end + 1} matched samples was{" "}
                {format(gap)}
                {unit && " " + unit} at A {format(warp.rows[0][peak] * ep.dt, 2)}{" "}
                s · B {format(warp.rows[1][peak] * ep.dt, 2)} s.
              </>
            ) : (
              <>
                {shorter && (
                  <b>
                    {shorter.name} ended at {time(end)} s.{" "}
                  </b>
                )}
                Peak {name.toLowerCase()} gap was {format(gap)}
                {unit && " " + unit} at {time(peak)} s.
              </>
            )}
          </footer>
        </div>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
