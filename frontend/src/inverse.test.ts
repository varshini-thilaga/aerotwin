import { describe, expect, it } from "vitest";
import {
  PLACEHOLDER_INVERSE_PARAMS,
  intervalPosition,
  metaForParam,
  paramRelativeError,
} from "./inverse";

describe("metaForParam", () => {
  it("returns known metadata for k", () => {
    const meta = metaForParam(PLACEHOLDER_INVERSE_PARAMS[0]!);
    expect(meta.unit).toBe("W/(m·K)");
    expect(meta.label).toContain("k");
  });

  it("synthesizes a valid range for unknown parameters", () => {
    const meta = metaForParam({ name: "h_hole_2", value: 1.0, ci_low: 0.8, ci_high: 1.2, converged: false });
    expect(meta.label).toBe("h hole 2");
    expect(meta.range[0]).toBeLessThan(0.8);
    expect(meta.range[1]).toBeGreaterThan(1.2);
  });
});

describe("intervalPosition", () => {
  it("maps low, value and high linearly inside [0, 100]", () => {
    const pos = intervalPosition(
      { name: "k", value: 15, ci_low: 12, ci_high: 18, converged: true },
      [10, 20],
    );
    expect(pos).toEqual([20, 50, 80]);
  });

  it("clamps values outside the range", () => {
    const pos = intervalPosition(
      { name: "k", value: 30, ci_low: 5, ci_high: 35, converged: true },
      [10, 20],
    );
    expect(pos).toEqual([0, 100, 100]);
  });
});

describe("paramRelativeError", () => {
  it("computes relative error against a non-zero truth", () => {
    expect(paramRelativeError(18, 20)).toBeCloseTo(0.1);
  });

  it("returns null when truth is missing or zero", () => {
    expect(paramRelativeError(18, undefined)).toBeNull();
    expect(paramRelativeError(18, 0)).toBeNull();
  });
});
