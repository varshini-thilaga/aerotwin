import { useEffect, useMemo, useState } from "react";
import BladeViewer from "./components/BladeViewer";
import { cssGradient, rangeOf } from "./components/Colormap";
import AnomalyPanel from "./components/AnomalyPanel";
import ErrorBoundary from "./components/ErrorBoundary";
import CompareView from "./components/CompareView";
import ConditionPanel from "./components/ConditionPanel";
import MetricsPanel from "./components/MetricsPanel";
import LayerPanel, { type Overlays } from "./components/LayerPanel";
import PointProbe from "./components/PointProbe";
import ReliabilityBadge from "./components/ReliabilityBadge";
import SensorReadout from "./components/SensorReadout";
import TimeSlider from "./components/TimeSlider";
import { ApiError, createClient } from "./api/client";
import { API_URL, apiEnabled } from "./api/config";
import { DEFAULT_CONDITION, buildRunRequest, clampCondition, type OperatingCondition, type RunRequest } from "./api/condition";
import type { MetricsPayload } from "./metricsTable";
import { detectAnomalies, firstAnomalyFrame } from "./anomalies";
import { findHotspots, reliabilityLevel } from "./reliability";
import { PLACEHOLDER_SENSORS, snapSensors } from "./sensors";
import type { BladeData, Layer, ViewMode } from "./types";

const FIXTURE_URL = "/fixtures/blade_v1_fixture.json";
const METRICS_URL = "/fixtures/metrics_fixture.json";

export default function App() {
  const [data, setData] = useState<BladeData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [layer, setLayer] = useState<Layer>("temperature");
  const [extruded, setExtruded] = useState(false);
  const [fixedRange, setFixedRange] = useState(true);
  const [probe, setProbe] = useState<number | null>(null);
  const [view, setView] = useState<ViewMode>("single");
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [condition, setCondition] = useState<OperatingCondition>(DEFAULT_CONDITION);
  const [pendingRequest, setPendingRequest] = useState<RunRequest | null>(null);
  const [runStatus, setRunStatus] = useState<string | null>(null);
  const client = useMemo(() => (apiEnabled ? createClient(API_URL) : null), []);

  const startRun = async (req: RunRequest) => {
    setPendingRequest(req);
    if (!client) {
      setRunStatus(null);
      return;
    }
    setRunStatus("Sending run request…");
    try {
      const r = await client.createRun(req);
      setRunStatus(`Run ${r.run_id} is ${r.status}.`);
    } catch (e) {
      setRunStatus(e instanceof ApiError ? e.message : "Run request failed.");
    }
  };
  const [overlays, setOverlays] = useState<Overlays>({ sensors: true, boundaries: false, hotspots: true });

  useEffect(() => {
    fetch(FIXTURE_URL)
      .then((r) => (r.ok ? (r.json() as Promise<BladeData>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e: Error) => setError(`Could not load ${FIXTURE_URL}: ${e.message}. Run geometry/export_fixture.py first.`));
  }, []);

  useEffect(() => {
    fetch(METRICS_URL)
      .then((r) => (r.ok ? (r.json() as Promise<MetricsPayload>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setMetrics)
      .catch(() => setMetrics(null));   // the metrics table is optional
  }, []);

  const current = useMemo(() => clampCondition(data?.condition ?? DEFAULT_CONDITION), [data]);
  useEffect(() => setCondition(current), [current]);

  const sensors = useMemo(
    () => (data ? snapSensors(data.nodes, data.sensors ?? PLACEHOLDER_SENSORS) : []),
    [data],
  );
  const anomalies = useMemo(
    () => (data?.measurements ? detectAnomalies(sensors, data.temperature, data.std, data.measurements, frame) : []),
    [data, sensors, frame],
  );
  const firstFlagged = useMemo(() => {
    const out: Record<string, number | null> = {};
    if (!data?.measurements) return out;
    for (const s of sensors) {
      const f = firstAnomalyFrame(s, data.temperature, data.std, data.measurements[s.id]);
      out[s.id] = f == null ? null : data.times[f]!;
    }
    return out;
  }, [data, sensors]);
  const markers = useMemo(() => {
    if (!overlays.sensors) return [];
    const status = new Map(anomalies.map((a) => [a.id, a.status] as const));
    return sensors.map((s) => {
      const st = status.get(s.id);
      return st === "anomaly" ? { ...s, color: 0xd64541 } : st === "watching" ? { ...s, color: 0xe0a030 } : s;
    });
  }, [overlays.sensors, sensors, anomalies]);

  const stdFrame = data ? data.std[frame] : undefined;
  const level = useMemo(() => (stdFrame ? reliabilityLevel(stdFrame) : "high"), [stdFrame]);
  const maxStd = useMemo(() => (stdFrame ? Math.max(...stdFrame) : 0), [stdFrame]);
  const hotspots = useMemo(() => (data && stdFrame ? findHotspots(data.nodes, stdFrame) : []), [data, stdFrame]);
  const flags = useMemo(() => (overlays.hotspots ? hotspots : []), [overlays.hotspots, hotspots]);

  const frames = data ? data[layer] : null;
  const range = useMemo<[number, number]>(() => {
    if (!frames) return [0, 1];
    return fixedRange ? rangeOf(frames) : rangeOf([frames[frame]!]);
  }, [frames, frame, fixedRange]);

  const reference = data?.reference;
  const compare = view === "compare" && reference != null;

  if (error) return <p className="state">{error}</p>;
  if (!data || !frames) return <p className="state">Loading blade section…</p>;

  return (
    <main className="app">
      <header>
        <h1>AeroTwin</h1>
        <p className="note">2D section field, extruded for visualization</p>
        {data.synthetic && <p className="warn">Synthetic fixture data, not a model result</p>}
        <ReliabilityBadge level={level} maxStd={maxStd} />
      </header>

      <ErrorBoundary label="The 3D view">
      {compare && data && reference ? (
        <CompareView data={{ ...data, reference }} frame={frame} extruded={extruded} />
      ) : (
      <BladeViewer
        mesh={data}
        values={frames[frame]!}
        range={range}
        extruded={extruded}
        onPick={setProbe}
        selected={probe}
        sensors={markers}
        showBoundaries={overlays.boundaries}
        flags={flags}
      />
      )}
      </ErrorBoundary>

      <LayerPanel
        layer={layer}
        onLayer={setLayer}
        overlays={overlays}
        onOverlays={setOverlays}
        extruded={extruded}
        onExtruded={setExtruded}
        fixedRange={fixedRange}
        onFixedRange={setFixedRange}
        view={view}
        onView={setView}
        canCompare={reference != null}
      />

      {!compare && overlays.sensors && (
        <SensorReadout
          sensors={sensors}
          values={frames[frame]!}
          unit="K"
          selected={probe}
          onSelect={setProbe}
        />
      )}

      {!compare && anomalies.length > 0 && (
        <AnomalyPanel results={anomalies} firstFlagged={firstFlagged} onSelect={setProbe} />
      )}

      {!compare && overlays.hotspots && hotspots.length > 0 && (
        <section className="sensors" aria-label="Uncertainty hotspots">
          {hotspots.map((h, i) => (
            <button
              key={h.node}
              type="button"
              className={probe === h.node ? "chip active" : "chip"}
              onClick={() => setProbe(h.node)}
              title={`Node ${h.node}`}
            >
              <span className="chip-id">H{i + 1}</span>
              <span className="chip-label">Highest uncertainty</span>
              <span className="chip-val">± {h.std.toFixed(0)} K</span>
            </button>
          ))}
        </section>
      )}

      {compare ? null : probe != null && data.nodes[probe] ? (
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

      <details className="more">
        <summary>Operating conditions</summary>
        <ConditionPanel
          condition={condition}
          current={current}
          onChange={setCondition}
          onApply={() => void startRun(buildRunRequest(data.mesh_id, condition))}
        />
        {pendingRequest && (
          <div className="request">
            <p className="hint">
              {client
                ? "Request sent to POST /api/v1/runs:"
                : "Backend not connected (set VITE_API_URL). This is the request that would be sent to POST /api/v1/runs:"}
            </p>
            {runStatus && <p className="note" role="status">{runStatus}</p>}
            <pre>{JSON.stringify(pendingRequest, null, 2)}</pre>
          </div>
        )}
      </details>

      {metrics && (
        <details className="more">
          <summary>Model comparison</summary>
          <MetricsPanel data={metrics} />
        </details>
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
