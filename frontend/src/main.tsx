import { useEffect, useMemo, useRef, useState } from "react";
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
  Repeat,
  X,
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
  const { end, lines, area } = data;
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
  loopRange,
  loopActive,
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
  const [loopStartInput, setLoopStartInput] = useState("");
  const [loopEndInput, setLoopEndInput] = useState("");
  const [loopActive, setLoopActive] = useState(false);
  const fields = useMemo(() => channels(ep), [ep]);
  const { col, name, unit } = fields[signal];
  const [extra, setExtra] = useState<number[]>([]);
  const primary = useMemo(() => series(ep, col), [ep, col]);
  const { peak, end, gap } = primary;
  const frame = position ?? peak;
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
  const frames = ep.runs.map((r) => r.frames[frame]);
  const values = frames.map((f) => f[col]);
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
  function choose(i: number) {
    const nextEp = episodes[i];
    const newEnd = Math.min(...nextEp.runs.map((r) => r.frames.length)) - 1;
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
    setExtra([]);
    setIndex(i);
    const close = firstClose(nextEp);
    setSignal((close?.column ?? 1) - 1);
    setPosition(close?.row ?? null);
    play(false);
    setOverlay(false);
  }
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
                    Δ {signed(values[1] - values[0])} {unit}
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
