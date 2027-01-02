/** Inverse parameter estimation metadata and helpers (k, h multipliers with confidence intervals).
 *  Placeholder values match the illustrative example in the REST contract (not real experiment results). */
import type { ParamEstimate } from "./api/client";

export interface ParamMeta {
  label: string;
  unit: string;
  digits: number;
  range: [number, number];
}

export const PARAM_META: Record<string, ParamMeta> = {
  k: { label: "Thermal conductivity (k)", unit: "W/(m·K)", digits: 2, range: [10, 26] },
  h_scale: { label: "Outer h multiplier", unit: "×", digits: 2, range: [0.5, 1.5] },
  h_mult_pressure_side: { label: "Pressure-side h multiplier", unit: "×", digits: 2, range: [0.5, 1.5] },
  h_mult_suction_side: { label: "Suction-side h multiplier", unit: "×", digits: 2, range: [0.5, 1.5] },
  h_mult_leading_edge: { label: "Leading-edge h multiplier", unit: "×", digits: 2, range: [0.5, 1.5] },
};

/** Illustrative placeholder estimates matching the Section 11 REST contract example. */
export const PLACEHOLDER_INVERSE_PARAMS: ParamEstimate[] = [
  { name: "k", value: 17.8, ci_low: 15.9, ci_high: 19.5, converged: true },
  { name: "h_mult_pressure_side", value: 0.94, ci_low: 0.70, ci_high: 1.20, converged: true },
];

export function metaForParam(p: ParamEstimate): ParamMeta {
  const known = PARAM_META[p.name];
  if (known) return known;
  const span = Math.max(Math.abs(p.ci_high - p.ci_low), Math.abs(p.value) * 0.2, 0.5);
  return {
    label: p.name.replace(/_/g, " "),
    unit: "",
    digits: 2,
    range: [Math.min(p.ci_low, p.value) - span * 0.5, Math.max(p.ci_high, p.value) + span * 0.5],
  };
}

/** Normalized [lowPct, valuePct, highPct] positions within the display range [0, 100]. */
export function intervalPosition(p: ParamEstimate, range = metaForParam(p).range): [number, number, number] {
  const [lo, hi] = range;
  const span = hi - lo;
  if (span <= 0) return [50, 50, 50];
  const clamp = (v: number) => Math.max(0, Math.min(100, ((v - lo) / span) * 100));
  return [clamp(p.ci_low), clamp(p.value), clamp(p.ci_high)];
}

/** Relative error |estimate - truth| / |truth| when a known reference value is supplied. */
export function paramRelativeError(value: number, truth: number | undefined): number | null {
  if (truth == null || !Number.isFinite(truth) || truth === 0) return null;
  return Math.abs(value - truth) / Math.abs(truth);
}
