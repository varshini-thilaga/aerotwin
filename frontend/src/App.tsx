import { useEffect, useMemo, useState } from "react";
import BladeViewer from "./components/BladeViewer";
import { cssGradient, rangeOf } from "./components/Colormap";
import AnomalyPanel from "./components/AnomalyPanel";
import ErrorBoundary from "./components/ErrorBoundary";
import CompareView from "./components/CompareView";
import ConditionPanel from "./components/ConditionPanel";
import InversePanel from "./components/InversePanel";
import MetricsPanel from "./components/MetricsPanel";
import LayerPanel, { type Overlays } from "./components/LayerPanel";
import PointProbe from "./components/PointProbe";
import ReliabilityBadge from "./components/ReliabilityBadge";
import SensorMarkers from "./components/SensorMarkers";
import TimeSlider from "./components/TimeSlider";
import { ApiError, createClient, type ParamEstimate } from "./api/client";
import { API_URL, apiEnabled } from "./api/config";
import { DEFAULT_CONDITION, buildRunRequest, clampCondition, type OperatingCondition, type RunRequest } from "./api/condition";
import { FrameBuffer, buildErrorBuffer } from "./frameBuffer";
import { PLACEHOLDER_INVERSE_PARAMS } from "./inverse";
import type { MetricsPayload } from "./metricsTable";
import { detectAnomalies, firstAnomalyFrame } from "./anomalies";
import { recommendLocalSensors, snapPlacements, type RecommendedSensor } from "./placement";
import { findHotspots, lowReliabilityMask, reliabilityLevel } from "./reliability";
import { PLACEHOLDER_SENSORS, snapSensors } from "./sensors";
import type { BladeData, Layer, ViewMode } from "./types";

const FIXTURE_URL = "/fixtures/blade_fixture.json";
const METRICS_URL = "/fixtures/metrics_fixture.json";

const LAYER_LABELS: Record<Layer, string> = {
  temperature: "Temperature",
  std: "Uncertainty (std)",
  error: "Abs. error vs reference",
};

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
  const [inverseParams, setInverseParams] = useState<ParamEstimate[]>([]);
  const [inversePlaceholder, setInversePlaceholder] = useState(false);
  const [inverseBusy, setInverseBusy] = useState(false);
  const [inverseNote, setInverseNote] = useState<string | null>(null);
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
    const loadFixture = () =>
      fetch(METRICS_URL)
        .then((r) => (r.ok ? (r.json() as Promise<MetricsPayload>) : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then(setMetrics)
        .catch(() => setMetrics(null));   // the metrics table is optional

    if (client) {
      client.getMetrics("all").then(setMetrics).catch(() => void loadFixture());
    } else {
      void loadFixture();
    }
  }, [client]);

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

  const holeCount = useMemo(() => {
    if (!data) return 0;
    return new Set(data.boundary_tags.filter((t) => t.startsWith("hole_"))).size;
  }, [data]);

  const sensors = useMemo(
    () => (data ? snapSensors(data.nodes, data.sensors ?? PLACEHOLDER_SENSORS) : []),
    [data],
  );
  const anomalies = useMemo(
    () => (data?.measurements ? detectAnomalies(sensors, data.temperature, data.std, data.measurements, frame) : []),
    [data, sensors, frame],
  );
  const anomalyCount = anomalies.filter((a) => a.status === "anomaly").length;
  const watchingCount = anomalies.filter((a) => a.status === "watching").length;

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
      return st === "anomaly" ? { ...s, color: 0xdc2626 } : st === "watching" ? { ...s, color: 0xd97706 } : s;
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

  const runInverse = async () => {
    setInverseBusy(true);
    setInverseNote(null);
    try {
      if (client && lastRunId) {
        const params = await client.requestInverse(lastRunId);
        setInverseParams(params);
        setInversePlaceholder(false);
        setInverseNote(`Loaded ${params.length} estimates from API run ${lastRunId}.`);
      } else {
        setInverseParams(PLACEHOLDER_INVERSE_PARAMS);
        setInversePlaceholder(true);
        setInverseNote(
          client
            ? "Start a run first to query the API; showing illustrative placeholder estimates."
            : "Backend offline; showing illustrative placeholder estimates.",
        );
      }
    } catch (e) {
      setInverseParams(PLACEHOLDER_INVERSE_PARAMS);
      setInversePlaceholder(true);
      const msg = e instanceof ApiError ? e.message : "Inverse request failed";
      setInverseNote(`${msg}. Showing illustrative placeholder estimates instead.`);
    } finally {
      setInverseBusy(false);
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

  const frameRange = useMemo<[number, number]>(() => {
    if (!currentValues) return [0, 0];
    return rangeOf([Array.from(currentValues)]);
  }, [currentValues]);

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
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">AT</div>
          <div>
            <h1>AeroTwin</h1>
            <p className="subtitle">Cooled Turbine Blade Thermal Digital Twin</p>
          </div>
        </div>
        <div className="header-meta">
          <span className="pill-meta">2D section field, extruded for visualization</span>
          <span className="pill-meta">{data.mesh_id}</span>
          {data.synthetic && <span className="pill-warn">Synthetic fixture data, not a model result</span>}
          <ReliabilityBadge level={level} maxStd={maxStd} />
        </div>
      </header>

      <section className="kpi-strip" aria-label="Current frame summary">
        <div className="kpi-card">
          <span className="kpi-label">Mesh Geometry</span>
          <strong className="kpi-value">{data.nodes.length} nodes</strong>
          <span className="kpi-sub">{data.triangles.length} triangles · {holeCount} cooling channels</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">{LAYER_LABELS[layer]} (t = {data.times[frame]?.toFixed(2) ?? "0.00"} s)</span>
          <strong className="kpi-value">{frameRange[0].toFixed(0)} – {frameRange[1].toFixed(0)} {unit}</strong>
          <span className="kpi-sub">{fixedRange ? "Fixed global colour scale" : "Auto-scaled to current frame"}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Max Uncertainty</span>
          <strong className="kpi-value">± {maxStd.toFixed(1)} K</strong>
          <span className="kpi-sub">Reliability: {level}{maskLowReliability ? " · low masked" : ""}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Monitoring</span>
          <strong className="kpi-value">{sensors.length} sensors{recommended.length > 0 ? ` · +${recommended.length} rec` : ""}</strong>
          <span className={`kpi-sub${anomalyCount > 0 ? " text-bad" : watchingCount > 0 ? " text-warn" : ""}`}>
            {anomalyCount > 0
              ? `${anomalyCount} anomaly flag${anomalyCount > 1 ? "s" : ""}`
              : watchingCount > 0
                ? `${watchingCount} watching`
                : "All sensors nominal"}
          </span>
        </div>
      </section>

      <section className="viewer-card">
        <div className="viewer-head">
          <span className="viewer-title">
            {compare ? "Comparison: Prediction, Reference & Error" : `${LAYER_LABELS[layer]} Field`}
            {extruded ? " (3D Extruded)" : " (2D Section)"}
          </span>
          <div className="marker-legend" aria-label="Overlay legend">
            <span><i className="dot dot-sensor" />Sensor</span>
            <span><i className="dot dot-watch" />Watching</span>
            <span><i className="dot dot-anomaly" />Anomaly halo</span>
            <span><i className="dot dot-hotspot" />Hotspot</span>
            <span><i className="dot dot-rec" />Recommended</span>
          </div>
        </div>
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
        <div className="legend">
          <span>{range[0].toFixed(0)} {unit}</span>
          <div className="bar" style={{ background: cssGradient() }} />
          <span>{range[1].toFixed(0)} {unit}</span>
        </div>
      </section>

      <TimeSlider times={data.times} frame={frame} onChange={setFrame} />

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
        <div className="panel-card">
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
        </div>
      )}

      {!compare && overlays.hotspots && hotspots.length > 0 && (
        <section className="panel-card sensors" aria-label="Uncertainty hotspots">
          <span className="section-label">Hotspots</span>
          {hotspots.map((h, i) => (
            <button
              key={h.node}
              type="button"
              className={probe === h.node ? "chip active" : "chip"}
              onClick={() => setProbe(h.node)}
              title={`Node ${h.node}`}
            >
              <span className="chip-id">H{i + 1}</span>
              <span className="chip-label">Peak uncertainty</span>
              <span className="chip-val">± {h.std.toFixed(0)} K</span>
            </button>
          ))}
        </section>
      )}

      <div className="dashboard-grid">
        {!compare && anomalies.length > 0 && (
          <AnomalyPanel results={anomalies} firstFlagged={firstFlagged} onSelect={setProbe} />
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
          <div className="panel-card empty-probe">
            <p className="hint">Click any point on the blade mesh, a sensor chip, or a recommended placement marker to inspect its temperature history, ±std band, and reference curve.</p>
          </div>
        )}
      </div>

      <details className="more">
        <summary>Operating conditions &amp; run request</summary>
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

      <details className="more">
        <summary>Inverse parameter estimation (k, h)</summary>
        <InversePanel
          params={inverseParams}
          placeholder={inversePlaceholder}
          busy={inverseBusy}
          statusNote={inverseNote}
          onRun={() => void runInverse()}
        />
      </details>

      {metrics && (
        <details className="more">
          <summary>Model comparison metrics</summary>
          <MetricsPanel data={metrics} />
        </details>
      )}
    </main>
  );
}
