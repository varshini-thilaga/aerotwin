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
import SensorMarkers from "./components/SensorMarkers";
import TimeSlider from "./components/TimeSlider";
import { ApiError, createClient } from "./api/client";
import { API_URL, apiEnabled } from "./api/config";
import { DEFAULT_CONDITION, buildRunRequest, clampCondition, type OperatingCondition, type RunRequest } from "./api/condition";
import { FrameBuffer, buildErrorBuffer } from "./frameBuffer";
import type { MetricsPayload } from "./metricsTable";
import { detectAnomalies, firstAnomalyFrame } from "./anomalies";
import { recommendLocalSensors, snapPlacements, type RecommendedSensor } from "./placement";
import { findHotspots, lowReliabilityMask, reliabilityLevel } from "./reliability";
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
  const [maskLowReliability, setMaskLowReliability] = useState(false);
  const [probe, setProbe] = useState<number | null>(null);
  const [view, setView] = useState<ViewMode>("single");
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [condition, setCondition] = useState<OperatingCondition>(DEFAULT_CONDITION);
  const [pendingRequest, setPendingRequest] = useState<RunRequest | null>(null);
  const [runStatus, setRunStatus] = useState<string | null>(null);
  const [lastRunId, setLastRunId] = useState<string | null>(null);
  const [placementK, setPlacementK] = useState(3);
  const [recommended, setRecommended] = useState<RecommendedSensor[]>([]);
  const [placementBusy, setPlacementBusy] = useState(false);
  const [placementNote, setPlacementNote] = useState<string | null>(null);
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
      setLastRunId(r.run_id);
      setRunStatus(`Run ${r.run_id} is ${r.status}.`);
    } catch (e) {
      setRunStatus(e instanceof ApiError ? e.message : "Run request failed.");
    }
  };
  const [overlays, setOverlays] = useState<Overlays>({
    sensors: true,
    boundaries: false,
    hotspots: true,
    recommended: true,
  });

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

  const buffers = useMemo(() => {
    if (!data) return null;
    const temperature = new FrameBuffer(data.temperature);
    const std = new FrameBuffer(data.std);
    const reference = data.reference ? new FrameBuffer(data.reference) : null;
    const err = reference ? buildErrorBuffer(temperature, reference) : null;
    return { temperature, std, reference, error: err };
  }, [data]);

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
  const anomalyRegions = useMemo(() => {
    const byId = new Map(sensors.map((s) => [s.id, s] as const));
    return anomalies
      .filter((a) => a.status === "anomaly")
      .map((a) => byId.get(a.id))
      .filter((s): s is NonNullable<typeof s> => s != null)
      .map((s) => ({ x: s.x, y: s.y }));
  }, [sensors, anomalies]);

  const runPlacement = async () => {
    if (!data) return;
    setPlacementBusy(true);
    setPlacementNote(null);
    try {
      if (client && lastRunId) {
        const apiRecs = await client.requestPlacement(lastRunId, placementK);
        setRecommended(snapPlacements(data.nodes, apiRecs, "api"));
        setPlacementNote(`Loaded ${apiRecs.length} recommendations from API run ${lastRunId}.`);
      } else {
        const localRecs = recommendLocalSensors(data.nodes, data.std, sensors, placementK);
        setRecommended(localRecs);
        setPlacementNote(
          client
            ? "Start a run first to query the API; showing local placeholder recommendations."
            : "Backend offline; showing local greedy-variance placeholder recommendations.",
        );
      }
    } catch (e) {
      const localRecs = recommendLocalSensors(data.nodes, data.std, sensors, placementK);
      setRecommended(localRecs);
      const msg = e instanceof ApiError ? e.message : "Placement request failed";
      setPlacementNote(`${msg}. Showing local placeholder recommendations instead.`);
    } finally {
      setPlacementBusy(false);
    }
  };

  const stdFrame = data ? data.std[frame] : undefined;
  const level = useMemo(() => (stdFrame ? reliabilityLevel(stdFrame) : "high"), [stdFrame]);
  const maxStd = useMemo(() => (stdFrame ? Math.max(...stdFrame) : 0), [stdFrame]);
  const hotspots = useMemo(() => (data && stdFrame ? findHotspots(data.nodes, stdFrame) : []), [data, stdFrame]);
  const flags = useMemo(() => (overlays.hotspots ? hotspots : []), [overlays.hotspots, hotspots]);
  const reliabilityMask = useMemo(
    () => (maskLowReliability && stdFrame ? lowReliabilityMask(stdFrame) : undefined),
    [maskLowReliability, stdFrame],
  );

  const activeBuffer = useMemo(() => {
    if (!buffers) return null;
    if (layer === "error") return buffers.error ?? buffers.temperature;
    return buffers[layer];
  }, [buffers, layer]);

  const currentValues = useMemo(() => activeBuffer?.getFrame(frame) ?? null, [activeBuffer, frame]);

  const range = useMemo<[number, number]>(() => {
    if (!activeBuffer || !currentValues) return [0, 1];
    return fixedRange ? activeBuffer.range() : rangeOf([Array.from(currentValues)]);
  }, [activeBuffer, currentValues, fixedRange]);

  const reference = data?.reference;
  const compare = view === "compare" && reference != null;
  const unit = layer === "error" ? "K err" : "K";
  const recMarkers = useMemo(
    () => (overlays.recommended ? recommended.map((r) => ({ x: r.x, y: r.y })) : []),
    [overlays.recommended, recommended],
  );

  if (error) return <p className="state">{error}</p>;
  if (!data || !currentValues) return <p className="state">Loading blade section…</p>;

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
        values={currentValues}
        range={range}
        extruded={extruded}
        onPick={setProbe}
        selected={probe}
        sensors={markers}
        recommendedSensors={recMarkers}
        showBoundaries={overlays.boundaries}
        flags={flags}
        anomalyRegions={anomalyRegions}
        mask={reliabilityMask}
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
        maskLowReliability={maskLowReliability}
        onMaskLowReliability={setMaskLowReliability}
        view={view}
        onView={setView}
        canCompare={reference != null}
      />

      {!compare && overlays.sensors && (
        <SensorMarkers
          sensors={sensors}
          recommended={recommended}
          values={currentValues}
          unit={unit}
          selected={probe}
          onSelect={setProbe}
          showRecommended={overlays.recommended}
          k={placementK}
          onKChange={setPlacementK}
          onRecommend={() => void runPlacement()}
          onClearRecommended={() => {
            setRecommended([]);
            setPlacementNote(null);
          }}
          busy={placementBusy}
          statusNote={placementNote}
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
          reference={reference ? reference.map((f) => f[probe]!) : undefined}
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
        <span>{range[0].toFixed(0)} {unit}</span>
        <div className="bar" style={{ background: cssGradient() }} />
        <span>{range[1].toFixed(0)} {unit}</span>
      </footer>
    </main>
  );
}
