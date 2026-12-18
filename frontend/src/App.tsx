import { useEffect, useMemo, useState } from "react";
import BladeViewer from "./components/BladeViewer";
import PointProbe from "./components/PointProbe";
import TimeSlider from "./components/TimeSlider";
import { cssGradient, rangeOf } from "./components/Colormap";
import type { BladeData, Layer } from "./types";

const FIXTURE_URL = "/fixtures/blade_v1_fixture.json";

export default function App() {
  const [data, setData] = useState<BladeData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [layer, setLayer] = useState<Layer>("temperature");
  const [extruded, setExtruded] = useState(false);
  const [fixedRange, setFixedRange] = useState(true);
  const [probe, setProbe] = useState<number | null>(null);

  useEffect(() => {
    fetch(FIXTURE_URL)
      .then((r) => (r.ok ? (r.json() as Promise<BladeData>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e: Error) => setError(`Could not load ${FIXTURE_URL}: ${e.message}. Run geometry/export_fixture.py first.`));
  }, []);

  const frames = data ? data[layer] : null;
  const range = useMemo<[number, number]>(() => {
    if (!frames) return [0, 1];
    return fixedRange ? rangeOf(frames) : rangeOf([frames[frame]!]);
  }, [frames, frame, fixedRange]);

  if (error) return <p className="state">{error}</p>;
  if (!data || !frames) return <p className="state">Loading blade section…</p>;

  const unit = "K";
  return (
    <main className="app">
      <header>
        <h1>AeroTwin</h1>
        <p className="note">2D section field, extruded for visualization</p>
        {data.synthetic && <p className="warn">Synthetic fixture data, not a model result</p>}
      </header>

      <BladeViewer mesh={data} values={frames[frame]!} range={range} extruded={extruded} onPick={setProbe} selected={probe} />

      <section className="controls">
        <label>
          Layer
          <select value={layer} onChange={(e) => setLayer(e.target.value as Layer)}>
            <option value="temperature">Temperature</option>
            <option value="std">Uncertainty (std)</option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={extruded} onChange={(e) => setExtruded(e.target.checked)} />
          Extrude
        </label>
        <label className="check">
          <input type="checkbox" checked={fixedRange} onChange={(e) => setFixedRange(e.target.checked)} />
          Fixed colour range
        </label>
      </section>

      {probe != null && data.nodes[probe] ? (
        <PointProbe
          times={data.times}
          temperature={data.temperature.map((f) => f[probe]!)}
          std={data.std.map((f) => f[probe]!)}
          node={probe}
          x={data.nodes[probe]![0]}
          y={data.nodes[probe]![1]}
          currentTime={data.times[frame]!}
        />
      ) : (
        <p className="hint">Click a point on the blade to see its temperature over time.</p>
      )}

      <TimeSlider times={data.times} frame={frame} onChange={setFrame} />

      <footer className="legend">
        <span>{range[0].toFixed(0)} {unit}</span>
        <div className="bar" style={{ background: cssGradient() }} />
        <span>{range[1].toFixed(0)} {unit}</span>
      </footer>
    </main>
  );
}
