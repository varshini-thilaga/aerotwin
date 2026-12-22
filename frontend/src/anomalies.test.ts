import { describe, expect, it } from "vitest";
import { detectAnomalies, explain, firstAnomalyFrame, isAnomalous } from "./anomalies";
import type { SnappedSensor } from "./sensors";

const sensor: SnappedSensor = { id: "S1", label: "Test", x: 0, y: 0, node: 0 };
const temperature = [[500], [500], [500]];
const std = [[5], [5], [5]];

describe("isAnomalous", () => {
  it("ignores deviations inside both limits", () => expect(isAnomalous(8, 5)).toBe(false));
  it("flags large deviations", () => expect(isAnomalous(30, 5)).toBe(true));
  it("flags negative deviations too", () => expect(isAnomalous(-30, 5)).toBe(true));
  it("does not flag when uncertainty is large", () => expect(isAnomalous(30, 20)).toBe(false));
  it("respects the minimum deviation", () => expect(isAnomalous(4, 0.5)).toBe(false));
});

describe("detectAnomalies", () => {
  it("reports deviation and sigma", () => {
    const [r] = detectAnomalies([sensor], temperature, std, { S1: [500, 520, 560] }, 2);
    expect(r!.deviation).toBe(60);
    expect(r!.sigma).toBe(12);
    expect(r!.anomalous).toBe(true);
  });
  it("skips sensors with no measurements", () => {
    expect(detectAnomalies([sensor], temperature, std, {}, 0)).toEqual([]);
  });
});

describe("firstAnomalyFrame", () => {
  it("finds the first flagged frame", () => {
    expect(firstAnomalyFrame(sensor, temperature, std, [500, 505, 560])).toBe(2);
  });
  it("returns null when never flagged", () => {
    expect(firstAnomalyFrame(sensor, temperature, std, [500, 502, 505])).toBeNull();
  });
});

describe("explain", () => {
  it("says within range for normal sensors", () => {
    const [r] = detectAnomalies([sensor], temperature, std, { S1: [500, 500, 502] }, 2);
    expect(explain(r!)).toContain("Within");
  });
  it("mentions direction and size for anomalies", () => {
    const [r] = detectAnomalies([sensor], temperature, std, { S1: [500, 500, 560] }, 2);
    expect(explain(r!)).toContain("60 K above");
  });
});
