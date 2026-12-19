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
  const { end, sharedEnd, lines, area } = data;
  const pct = (i: number) => (end > 0 ? (i / end) * 100 : 0) + "%";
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
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>([]);
  const primary = useMemo(() => series(ep, col), [ep, col]);
  const { peak, end, sharedEnd, gap } = primary;
  const frame = Math.min(end, position ?? peak);
  const rawFrames = ep.runs.map((r) => r.frames[frame]);
  const ended = ep.runs.map((r) => frame >= r.frames.length);
  const hopperFrames = ep.runs.map(
    (r) => r.frames[Math.min(frame, r.frames.length - 1)],
  );
  const values = rawFrames.map((f) => (f ? f[col] : undefined));
  const shared = frame <= sharedEnd && values[0] !== undefined && values[1] !== undefined;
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
    const close = firstClose(episodes[i]);
    setSignal((close?.column ?? 1) - 1);
    setPosition(close?.row ?? null);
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
