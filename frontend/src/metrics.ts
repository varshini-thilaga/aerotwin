/** Error between a prediction and a reference field (same units, same node order). */
export function errorField(pred: number[], ref: number[]): number[] {
  return pred.map((p, i) => Math.abs(p - ref[i]!));
}

export interface ErrorMetrics {
  mae: number;
  rmse: number;
  max: number;
  relL2: number;
}

export function errorMetrics(pred: number[], ref: number[]): ErrorMetrics {
  const n = pred.length;
  if (n === 0) return { mae: 0, rmse: 0, max: 0, relL2: 0 };
  let sum = 0;
  let sq = 0;
  let refSq = 0;
  let max = 0;
  for (let i = 0; i < n; i++) {
    const r = ref[i]!;
    const e = Math.abs(pred[i]! - r);
    sum += e;
    sq += e * e;
    refSq += r * r;
    if (e > max) max = e;
  }
  return {
    mae: sum / n,
    rmse: Math.sqrt(sq / n),
    max,
    relL2: refSq > 0 ? Math.sqrt(sq) / Math.sqrt(refSq) : 0,
  };
}
