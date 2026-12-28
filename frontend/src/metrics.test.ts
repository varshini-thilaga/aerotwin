import { describe, expect, it } from "vitest";
import { errorField, errorMetrics } from "./metrics";

describe("errorField", () => {
  it("returns absolute differences", () => {
    expect(errorField([10, 5, 7], [8, 9, 7])).toEqual([2, 4, 0]);
  });
});

describe("errorMetrics", () => {
  it("is zero for identical fields", () => {
    expect(errorMetrics([1, 2, 3], [1, 2, 3])).toEqual({ mae: 0, rmse: 0, max: 0 });
  });
  it("computes MAE, RMSE and max", () => {
    const m = errorMetrics([0, 0], [3, 4]);
    expect(m.mae).toBeCloseTo(3.5);
    expect(m.rmse).toBeCloseTo(Math.sqrt(12.5));
    expect(m.max).toBe(4);
  });
  it("handles empty input", () => {
    expect(errorMetrics([], [])).toEqual({ mae: 0, rmse: 0, max: 0 });
  });
});
