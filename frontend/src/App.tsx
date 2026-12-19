import { useEffect, useMemo, useState } from "react";
import BladeViewer from "./components/BladeViewer";
import { cssGradient, rangeOf } from "./components/Colormap";
import LayerPanel, { type Overlays } from "./components/LayerPanel";
import PointProbe from "./components/PointProbe";
import SensorReadout from "./components/SensorReadout";
import TimeSlider from "./components/TimeSlider";
import { PLACEHOLDER_SENSORS, snapSensors } from "./sensors";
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
  const [overlays, setOverlays] = useState<Overlays>({ sensors: true, boundaries: false });

  useEffect(() => {
    fetch(FIXTURE_URL)
      .then((r) => (r.ok ? (r.json() as Promise<BladeData>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e: Error) => setError(`Could not load ${FIXTURE_URL}: ${e.message}. Run geometry/export_fixture.py first.`));
  }, []);

  const sensors = useMemo(() => (data ? snapSensors(data.nodes, PLACEHOLDER_SENSORS) : []), [data]);
  const markers = useMemo(() => (overlays.sensors ? sensors : []), [overlays.sensors, sensors]);

  const frames = data ? data[layer] : null;
  const range = useMemo<[number, number]>(() => {
    if (!frames) return [0, 1];
    return fixedRange ? rangeOf(frames) : rangeOf([frames[frame]!]);
  }, [frames, frame, fixedRange]);

  if (error) return <p className="state">{error}</p>;
  if (!data || !frames) return <p className="state">Loading blade section…</p>;

  return (
    <main className="app">
      <header>
        <h1>AeroTwin</h1>
        <p className="note">2D section field, extruded for visualization</p>
        {data.synthetic && <p className="warn">Synthetic fixture data, not a model result</p>}
      </header>

      <BladeViewer
        mesh={data}
        values={frames[frame]!}
        range={range}
        extruded={extruded}
        onPick={setProbe}
        selected={probe}
        sensors={markers}
        showBoundaries={overlays.boundaries}
      />

      <LayerPanel
        layer={layer}
        onLayer={setLayer}
        overlays={overlays}
        onOverlays={setOverlays}
        extruded={extruded}
        onExtruded={setExtruded}
        fixedRange={fixedRange}
        onFixedRange={setFixedRange}
      />

      {overlays.sensors && (
        <SensorReadout
          sensors={sensors}
          values={frames[frame]!}
          unit="K"
          selected={probe}
          onSelect={setProbe}
        />
      )}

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
        <p className="hint">Click a point on the blade, or a sensor chip, to see its temperature over time.</p>
      )}

      <TimeSlider times={data.times} frame={frame} onChange={setFrame} />

      <footer className="legend">
        <span>{range[0].toFixed(0)} K</span>
        <div className="bar" style={{ background: cssGradient() }} />
        <span>{range[1].toFixed(0)} K</span>
      </footer>
    </main>
  );
}
