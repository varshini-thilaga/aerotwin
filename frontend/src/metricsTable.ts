/** Model comparison table (NN vs PINN vs adaptive vs full). Values come from GET /api/v1/metrics. */
export interface MetricColumn {
  key: string;
  label: string;
  unit: string;
  better: "lower" | { target: number };    // lower is better, or closest to a target (e.g. 0.90 coverage)
  digits: number;
}

export const COLUMNS: MetricColumn[] = [
  { key: "mae_K", label: "MAE", unit: "K", better: "lower", digits: 2 },
  { key: "rmse_K", label: "RMSE", unit: "K", better: "lower", digits: 2 },
  { key: "rel_l2", label: "Relative L2", unit: "", better: "lower", digits: 3 },
  { key: "coverage_90", label: "90% coverage", unit: "", better: { target: 0.9 }, digits: 2 },
  { key: "inference_ms", label: "Inference", unit: "ms", better: "lower", digits: 1 },
];

export interface ModelRow {
  model: string;
  label: string;
  values: Record<string, number | null>;
}

export interface MetricsPayload {
  schema_version: string;
  placeholder?: boolean;
  rows: ModelRow[];
}

/** For each column, the model keys that have the best value (ties allowed). null values are ignored. */
export function bestPerColumn(rows: ModelRow[], columns: MetricColumn[] = COLUMNS): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const c of columns) {
    let bestScore = Infinity;
    let winners: string[] = [];
    for (const r of rows) {
      const v = r.values[c.key];
      if (v == null) continue;
      const score = c.better === "lower" ? v : Math.abs(v - c.better.target);
      if (score < bestScore) {
        bestScore = score;
        winners = [r.model];
      } else if (score === bestScore) {
        winners.push(r.model);
      }
    }
    out[c.key] = winners;
  }
  return out;
}

export function formatValue(v: number | null | undefined, digits: number): string {
  return v == null || !Number.isFinite(v) ? "n/a" : v.toFixed(digits);
}
