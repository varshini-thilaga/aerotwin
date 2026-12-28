/** Rule-based sensor check: compare each sensor reading with the model prediction and its uncertainty.
 *  A sensor is flagged only when it stays outside the expected range for PERSISTENCE_STEPS frames in a row,
 *  so one noisy reading does not raise an alarm. Thresholds are placeholders until the model team calibrates them. */
import type { SnappedSensor } from "./sensors";

export const SIGMA_K = 2;              // outside when the deviation exceeds this many std
export const MIN_DEVIATION_K = 10;     // ...and is at least this large in Kelvin
export const PERSISTENCE_STEPS = 3;    // consecutive frames needed before a sensor is flagged

export type SensorStatus = "normal" | "watching" | "anomaly";

export interface AnomalyResult {
  id: string;
  label: string;
  node: number;
  measured: number;
  predicted: number;
  std: number;
  deviation: number;      // measured - predicted, Kelvin
  sigma: number;          // |deviation| / std
  exceeding: boolean;     // outside the expected range in this frame
  consecutive: number;    // frames in a row (ending at this one) outside the expected range
  anomalous: boolean;     // exceeding for at least `window` frames in a row
  status: SensorStatus;
}

export function isAnomalous(deviation: number, std: number, k = SIGMA_K, minDev = MIN_DEVIATION_K): boolean {
  return Math.abs(deviation) > Math.max(k * std, minDev);
}

function exceedsAt(
  node: number, temperature: number[][], std: number[][], measured: number[], f: number,
): boolean | null {
  const m = measured[f];
  const p = temperature[f]?.[node];
  const sd = std[f]?.[node];
  if (m == null || p == null || sd == null) return null;
  return isAnomalous(m - p, sd);
}

/** Number of consecutive frames, ending at `frame`, in which the sensor is outside the expected range. */
export function consecutiveExceedances(
  node: number, temperature: number[][], std: number[][], measured: number[] | undefined, frame: number,
): number {
  if (!measured) return 0;
  let n = 0;
  for (let f = frame; f >= 0; f--) {
    if (exceedsAt(node, temperature, std, measured, f) !== true) break;
    n++;
  }
  return n;
}

export function detectAnomalies(
  sensors: SnappedSensor[],
  temperature: number[][],
  std: number[][],
  measurements: Record<string, number[]>,
  frame: number,
  window = PERSISTENCE_STEPS,
): AnomalyResult[] {
  const out: AnomalyResult[] = [];
  for (const s of sensors) {
    const series = measurements[s.id];
    const measured = series?.[frame];
    const predicted = temperature[frame]?.[s.node];
    const sd = std[frame]?.[s.node];
    if (measured == null || predicted == null || sd == null) continue;
    const deviation = measured - predicted;
    const exceeding = isAnomalous(deviation, sd);
    const consecutive = consecutiveExceedances(s.node, temperature, std, series, frame);
    const anomalous = consecutive >= window;
    out.push({
      id: s.id, label: s.label, node: s.node, measured, predicted, std: sd, deviation,
      sigma: sd > 0 ? Math.abs(deviation) / sd : Infinity,
      exceeding, consecutive, anomalous,
      status: anomalous ? "anomaly" : exceeding ? "watching" : "normal",
    });
  }
  return out;
}

/** Onset frame of the first persistent anomaly (the first frame of the run that reached `window`), or null. */
export function firstAnomalyFrame(
  sensor: SnappedSensor,
  temperature: number[][],
  std: number[][],
  measured: number[] | undefined,
  window = PERSISTENCE_STEPS,
): number | null {
  if (!measured) return null;
  for (let f = 0; f < measured.length; f++) {
    if (consecutiveExceedances(sensor.node, temperature, std, measured, f) >= window) return f - window + 1;
  }
  return null;
}

/** Plain-language explanation. Rule-based hints, not a diagnosis. */
export function explain(r: AnomalyResult, window = PERSISTENCE_STEPS): string {
  if (r.status === "normal") return "Within the expected range of the model.";
  const dir = r.deviation > 0 ? "above" : "below";
  const where =
    `Reads ${r.measured.toFixed(0)} K, ${Math.abs(r.deviation).toFixed(0)} K ${dir} the prediction of ` +
    `${r.predicted.toFixed(0)} K (±${r.std.toFixed(0)} K, ${r.sigma.toFixed(1)} σ).`;
  if (r.status === "watching") {
    return `${where} Outside the expected range for ${r.consecutive} of ${window} steps needed, so it is not flagged yet.`;
  }
  return (
    `${where} Outside the expected range for ${r.consecutive} steps in a row. ` +
    `Check the sensor first. A lasting offset can also point to a blocked or leaking cooling hole nearby, or to model error at this point.`
  );
}
