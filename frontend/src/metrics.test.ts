import { describe, expect, it } from "vitest";
import { errorField, errorMetrics } from "./metrics";

describe("errorField", () => {
  it("returns absolute differences", () => {
    expect(errorField([10, 5, 7], [8, 9, 7])).toEqual([2, 4, 0]);
  });
});

describe("errorMetrics", () => {
  it("is zero for identical fields", () => {
    expect(errorMetrics([1, 2, 3], [1, 2, 3])).toEqual({ mae: 0, rmse: 0, max: 0, relL2: 0 });
  });
  it("computes MAE, RMSE, max and relative L2", () => {
    const m = errorMetrics([0, 0], [3, 4]);
    expect(m.mae).toBeCloseTo(3.5);
    expect(m.rmse).toBeCloseTo(Math.sqrt(12.5));
    expect(m.max).toBe(4);
    expect(m.relL2).toBeCloseTo(1.0);
  });
  it("handles zero reference norm cleanly", () => {
    expect(errorMetrics([2, 2], [0, 0]).relL2).toBe(0);
  });
  it("handles empty input", () => {
    expect(errorMetrics([], [])).toEqual({ mae: 0, rmse: 0, max: 0, relL2: 0 });
  });
});
