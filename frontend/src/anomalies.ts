/** Rule-based sensor check: compare each sensor reading with the model prediction and its uncertainty.
 *  Thresholds are placeholders until the model team calibrates them. */
import type { SnappedSensor } from "./sensors";

export const SIGMA_K = 2;            // flag when the deviation exceeds this many std
export const MIN_DEVIATION_K = 10;   // ...and is at least this large in Kelvin

export interface AnomalyResult {
  id: string;
  label: string;
  node: number;
  measured: number;
  predicted: number;
  std: number;
  deviation: number;     // measured - predicted, Kelvin
  sigma: number;         // |deviation| / std
  anomalous: boolean;
}

export function isAnomalous(deviation: number, std: number, k = SIGMA_K, minDev = MIN_DEVIATION_K): boolean {
  return Math.abs(deviation) > Math.max(k * std, minDev);
}

export function detectAnomalies(
  sensors: SnappedSensor[],
  temperature: number[][],
  std: number[][],
  measurements: Record<string, number[]>,
  frame: number,
): AnomalyResult[] {
  const out: AnomalyResult[] = [];
  for (const s of sensors) {
    const series = measurements[s.id];
    const measured = series?.[frame];
    const predicted = temperature[frame]?.[s.node];
    const sd = std[frame]?.[s.node];
    if (measured == null || predicted == null || sd == null) continue;
    const deviation = measured - predicted;
    out.push({
      id: s.id, label: s.label, node: s.node, measured, predicted, std: sd, deviation,
      sigma: sd > 0 ? Math.abs(deviation) / sd : Infinity,
      anomalous: isAnomalous(deviation, sd),
    });
  }
  return out;
}

/** First frame at which a sensor is flagged, or null if it never is. */
export function firstAnomalyFrame(
  sensor: SnappedSensor,
  temperature: number[][],
  std: number[][],
  measured: number[] | undefined,
): number | null {
  if (!measured) return null;
  for (let f = 0; f < measured.length; f++) {
    const p = temperature[f]?.[sensor.node];
    const sd = std[f]?.[sensor.node];
    if (p == null || sd == null) continue;
    if (isAnomalous(measured[f]! - p, sd)) return f;
  }
  return null;
}

/** Plain-language explanation. Rule-based hints, not a diagnosis. */
export function explain(r: AnomalyResult): string {
  if (!r.anomalous) return "Within the expected range of the model.";
  const dir = r.deviation > 0 ? "above" : "below";
  return (
    `Reads ${r.measured.toFixed(0)} K, ${Math.abs(r.deviation).toFixed(0)} K ${dir} the prediction of ` +
    `${r.predicted.toFixed(0)} K (±${r.std.toFixed(0)} K, ${r.sigma.toFixed(1)} σ). This is outside the expected range. ` +
    `Check the sensor first. A lasting offset can also point to a blocked or leaking cooling hole nearby, or to model error at this point.`
  );
}
