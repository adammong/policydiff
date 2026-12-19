import { useState } from "react";
import {
  ArrowUpRight,
  ChevronsLeftRight,
  ChevronsRightLeft,
  Columns2,
  ChartNoAxesCombined,
  FolderOpen,
  GitCompareArrows,
  Link2,
  Unlink,
} from "lucide-react";
import { format, signed, type Episode } from "./data";
import type { MilestoneInfo } from "./sync";

export type View = "recordings" | "compare" | "analyze";

export function Header({
  view,
  setView,
  ep,
}: {
  view: View;
  setView: (v: View) => void;
  ep: Episode;
}) {
  return (
    <header className="app-header">
      <button
        className="brand"
        onClick={() => setView("recordings")}
        aria-label="PolicyDiff recording library"
      >
        <svg
          viewBox="0 0 24 24"
          width="22"
          height="22"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          aria-hidden="true"
        >
          <path d="M3 4h7v16H3M21 4h-7v16h7" />
        </svg>
        PolicyDiff
      </button>
      <span className="wide">/</span>
      <button
        className="library-link wide"
        aria-pressed={view === "recordings"}
        onClick={() => setView("recordings")}
      >
        <FolderOpen />
        Recordings
      </button>
      <span className="sr-only">
        {ep.runs[0].name} versus {ep.runs[1].name}
      </span>
      <div className="modes">
        <button
          aria-pressed={view === "compare"}
          onClick={() => setView("compare")}
        >
          <Columns2 />
          Compare
        </button>
        <button
          aria-pressed={view === "analyze"}
          onClick={() => setView("analyze")}
        >
          <ChartNoAxesCombined />
          Analyze
        </button>
      </div>
    </header>
  );
}

export function Recordings({
  episodes,
  open,
}: {
  episodes: Episode[];
  open: (index: number, frame: number) => void;
}) {
  return (
    <div className="recordings">
      <h1>Recordings</h1>
      {episodes.map((ep, i) => {
        const [a, b] = ep.runs;
        const full = { label: "Full comparison", row: 0 };
        const clips =
          episodes.length === 1
            ? [full, ...(ep.gripperEvents ?? []).filter((e) => e.run === 0)]
            : [full];
        return (
          <div key={i}>
            <h2>
              {ep.task || "Hopper"} · Seed {ep.seed}
            </h2>
            {clips.map(({ label, row }, j) => {
              const image: unknown = ep.signals && a.frames[row]?.at(-1);
              return (
                <button key={j} onClick={() => open(i, row)}>
                  {typeof image === "string" && (
                    <img src={"data:image/jpeg;base64," + image} alt="" />
                  )}
                  <div>
                    <b>{label}</b>
                    <small>
                      {a.name} / {b.name}
                    </small>
                  </div>
                  <code>
                    {format(
                      ep.dt *
                        (j
                          ? row
                          : Math.max(a.frames.length, b.frames.length) - 1),
                      2,
                    )}{" "}
                    s
                  </code>
                  <ArrowUpRight />
                </button>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

export function WipeHandle({
  cut,
  setCut,
}: {
  cut: number;
  setCut: (n: number) => void;
}) {
  return (
    <div className="wipe-control">
      <div className="divider" style={{ left: cut + "%" }}>
        <ChevronsLeftRight />
      </div>
      <input
        type="range"
        aria-label="Reveal baseline"
        min="0"
        max="100"
        value={cut}
        onChange={(e) => setCut(+e.target.value)}
      />
    </div>
  );
}

type Pair = MilestoneInfo["pairs"][number];
function eventName([a]: Pair) {
  if (a.label === "Open 1") return "First open";
  if (a.label === "Close 1") return "First close";
  if (a.label === "Open 2") return "Reopen";
  return a.label;
}
export function EventStrip({
  ep,
  pairs,
  selected,
  aligned,
  jump,
}: {
  ep: Episode;
  pairs: Pair[];
  selected: Pair;
  aligned: boolean;
  jump: (pair: Pair, align: boolean) => void;
}) {
  const [a, b] = selected;
  const delta = (b.row - a.row) * ep.dt;
  const [left, right] = ep.runs;
  return (
    <div className="paired-events">
      <div className="event-list">
        {pairs.map((pair) => {
          const [first] = pair,
            Icon = first.high ? ChevronsLeftRight : ChevronsRightLeft;
          return (
            <button
              key={first.row}
              aria-pressed={selected === pair}
              onClick={() => jump(pair, aligned)}
            >
              <Icon />
              {eventName(pair)}
              <time>{format(first.row * ep.dt, 2)} s</time>
            </button>
          );
        })}
      </div>
      <div className="finding">
        <GitCompareArrows />
        <div aria-live="polite">
          <b>
            {eventName(selected)} ·{" "}
            {delta === 0
              ? "Same time"
              : (delta > 0 ? left : right).name +
                " leads by " +
                format(Math.abs(delta), 2) +
                " s"}
          </b>
          <small>
            {left.name} at {format(a.row * ep.dt, 2)} s　·　{right.name} at{" "}
            {format(b.row * ep.dt, 2)} s
          </small>
        </div>
        <button
          className="box"
          aria-pressed={aligned}
          onClick={() => jump(selected, !aligned)}
        >
          {aligned ? (
            <>
              <Unlink />
              Restore original timing
            </>
          ) : (
            <>
              <Link2 />
              Align this event
            </>
          )}
        </button>
      </div>
    </div>
  );
}

export function Inspector({
  ep,
  fields,
  frameLabel,
  signal,
  rows,
  selectSignal,
}: {
  ep: Episode;
  fields: { name: string; col: number }[];
  frameLabel: string;
  signal: number;
  rows: [number, number];
  selectSignal: (i: number) => void;
}) {
  const [group, setGroup] = useState("All");
  const frames = ep.runs.map((run, i) => run.frames[rows[i]]);
  return (
    <div className="inspector">
      <b>{frameLabel}</b>
      <div className="seg">
        {["All", "Measured", "Commands"].map((g) => (
          <button
            key={g}
            aria-pressed={group === g}
            onClick={() => setGroup(g)}
          >
            {g}
          </button>
        ))}
      </div>
      <table>
        <thead>
          <tr>
            <th>Signal</th>
            {ep.runs.map((run, i) => (
              <th key={i} title={run.name}>
                {run.name}
              </th>
            ))}
            <th>Δ B−A</th>
          </tr>
        </thead>
        <tbody>
          {fields.map(({ name, col }, i) => {
            const isAction = ep.signals
              ? col > ep.signals[0].length
              : col >= 12 && col <= 14;
            if (
              group !== "All" &&
              (col === (ep.signals ? 0 : 34) ||
                isAction !== (group === "Commands"))
            )
              return null;
            return (
              <tr key={i} className={signal === i ? "selected" : ""}>
                <td>
                  <button onClick={() => selectSignal(i)}>{name}</button>
                </td>
                {frames.map((f, k) => (
                  <td className={f ? "" : "ended"} key={k}>
                    {f ? format(f[col]) : "—"}
                  </td>
                ))}
                <td>
                  {frames[0] && frames[1]
                    ? signed(frames[1][col] - frames[0][col])
                    : "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
