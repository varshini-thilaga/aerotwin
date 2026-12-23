/** Operating-condition vector c = (T_gas_peak, h_scale, ramp_time), as in the REST contract (schema 1.0).
 *  Ranges are PLACEHOLDERS until P1 fixes the training envelope. */
export interface OperatingCondition {
  t_gas_peak_K: number;
  h_scale: number;
  ramp_s: number;
}

export interface Limit {
  min: number;
  max: number;
  step: number;
}

export const CONDITION_LIMITS: Record<keyof OperatingCondition, Limit> = {
  t_gas_peak_K: { min: 1100, max: 1600, step: 10 },
  h_scale: { min: 0.6, max: 1.4, step: 0.05 },
  ramp_s: { min: 5, max: 40, step: 1 },
};

export const DEFAULT_CONDITION: OperatingCondition = { t_gas_peak_K: 1400, h_scale: 1.0, ramp_s: 20 };

/** Names of the fields that are outside their allowed range. Empty means valid. */
export function validateCondition(c: OperatingCondition): (keyof OperatingCondition)[] {
  return (Object.keys(CONDITION_LIMITS) as (keyof OperatingCondition)[]).filter((k) => {
    const { min, max } = CONDITION_LIMITS[k];
    return !Number.isFinite(c[k]) || c[k] < min || c[k] > max;
  });
}

export function clampCondition(c: OperatingCondition): OperatingCondition {
  const out = { ...c };
  for (const k of Object.keys(CONDITION_LIMITS) as (keyof OperatingCondition)[]) {
    const { min, max } = CONDITION_LIMITS[k];
    out[k] = Math.min(max, Math.max(min, Number.isFinite(c[k]) ? c[k] : DEFAULT_CONDITION[k]));
  }
  return out;
}

export interface RunRequest {
  schema_version: "1.0";
  mesh_id: string;
  condition: OperatingCondition;
  model: string;
}

/** Body for POST /api/v1/runs. Sensors are added by the API client when readings exist. */
export function buildRunRequest(meshId: string, condition: OperatingCondition, model = "ensemble_adaptive"): RunRequest {
  return { schema_version: "1.0", mesh_id: meshId, condition, model };
}

export function sameCondition(a: OperatingCondition, b: OperatingCondition): boolean {
  return a.t_gas_peak_K === b.t_gas_peak_K && a.h_scale === b.h_scale && a.ramp_s === b.ramp_s;
}
