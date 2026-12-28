import { useEffect, useState } from "react";
import { keyAction, stepFrame } from "../keyboard";
import { SPEEDS, frameIntervalMs, nextFrame, type Speed } from "./playback";

interface Props {
  times: number[];                       // seconds, one per frame
  frame: number;
  onChange: (frame: number) => void;
}

export default function TimeSlider({ times, frame, onChange }: Props) {
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);
  const count = times.length;

  useEffect(() => {
    if (!playing || count <= 1) return;
    const id = window.setInterval(() => onChange(nextFrame(frame, count)), frameIntervalMs(speed));
    return () => window.clearInterval(id);
  }, [playing, speed, frame, count, onChange]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const action = keyAction(e.key, e.target as HTMLElement | null, e.ctrlKey || e.metaKey || e.altKey);
      if (!action) return;
      e.preventDefault();
      if (action === "toggle") setPlaying((p) => !p);
      else onChange(stepFrame(action, frame, count));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [frame, count, onChange]);

  return (
    <div className="timeslider">
      <button
        type="button"
        onClick={() => setPlaying((p) => !p)}
        aria-label={playing ? "Pause" : "Play"}
        disabled={count <= 1}
      >
        {playing ? "Pause" : "Play"}
      </button>
      <label className="grow">
        Time {times[frame]?.toFixed(2) ?? "0.00"} s
        <input
          type="range"
          min={0}
          max={Math.max(count - 1, 0)}
          value={frame}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </label>
      <label>
        Speed
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value) as Speed)}>
          {SPEEDS.map((s) => (
            <option key={s} value={s}>{s}x</option>
          ))}
        </select>
      </label>
      <span className="hint shortcuts">Keys: Space play/pause, ← → step, Home/End</span>
    </div>
  );
}
