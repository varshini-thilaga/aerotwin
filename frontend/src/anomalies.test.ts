import { describe, expect, it } from "vitest";
import {
  consecutiveExceedances, detectAnomalies, explain, firstAnomalyFrame, isAnomalous,
} from "./anomalies";
import type { SnappedSensor } from "./sensors";

const sensor: SnappedSensor = { id: "S1", label: "Test", x: 0, y: 0, node: 0 };
const frames = 6;
const temperature = Array.from({ length: frames }, () => [500]);
const std = Array.from({ length: frames }, () => [5]);

describe("isAnomalous", () => {
  it("ignores deviations inside both limits", () => expect(isAnomalous(8, 5)).toBe(false));
  it("flags large deviations", () => expect(isAnomalous(30, 5)).toBe(true));
  it("flags negative deviations too", () => expect(isAnomalous(-30, 5)).toBe(true));
  it("does not flag when uncertainty is large", () => expect(isAnomalous(30, 20)).toBe(false));
  it("respects the minimum deviation", () => expect(isAnomalous(4, 0.5)).toBe(false));
});

describe("consecutiveExceedances", () => {
  const series = [500, 560, 560, 500, 560, 560];
  it("counts back from the current frame", () => {
    expect(consecutiveExceedances(0, temperature, std, series, 2)).toBe(2);
    expect(consecutiveExceedances(0, temperature, std, series, 5)).toBe(2);
  });
  it("is zero when the current frame is normal", () => {
    expect(consecutiveExceedances(0, temperature, std, series, 3)).toBe(0);
  });
  it("is zero without measurements", () => {
    expect(consecutiveExceedances(0, temperature, std, undefined, 2)).toBe(0);
  });
});

describe("detectAnomalies with persistence", () => {
  const series = [500, 500, 560, 560, 560, 500];
  const at = (f: number) => detectAnomalies([sensor], temperature, std, { S1: series }, f)[0]!;
  it("is normal before the fault", () => expect(at(1).status).toBe("normal"));
  it("watches a first outlier without flagging it", () => {
    expect(at(2).status).toBe("watching");
    expect(at(3).status).toBe("watching");
  });
  it("flags once the outlier persists for 3 frames", () => {
    expect(at(4).status).toBe("anomaly");
    expect(at(4).anomalous).toBe(true);
    expect(at(4).consecutive).toBe(3);
  });
  it("returns to normal when readings recover", () => expect(at(5).status).toBe("normal"));
  it("a single spike never flags", () => {
    const r = detectAnomalies([sensor], temperature, std, { S1: [500, 500, 600, 500, 500, 500] }, 2)[0]!;
    expect(r.anomalous).toBe(false);
  });
  it("honours a custom window", () => {
    const r = detectAnomalies([sensor], temperature, std, { S1: series }, 3, 2)[0]!;
    expect(r.anomalous).toBe(true);
  });
  it("reports deviation and sigma", () => {
    expect(at(4).deviation).toBe(60);
    expect(at(4).sigma).toBe(12);
  });
  it("skips sensors with no measurements", () => {
    expect(detectAnomalies([sensor], temperature, std, {}, 0)).toEqual([]);
  });
});

describe("firstAnomalyFrame", () => {
  it("returns the onset, not the frame where the window filled", () => {
    expect(firstAnomalyFrame(sensor, temperature, std, [500, 500, 560, 560, 560, 560])).toBe(2);
  });
  it("returns null for short blips", () => {
    expect(firstAnomalyFrame(sensor, temperature, std, [500, 560, 560, 500, 500, 500])).toBeNull();
  });
  it("returns null when never flagged", () => {
    expect(firstAnomalyFrame(sensor, temperature, std, [500, 502, 505, 500, 501, 500])).toBeNull();
  });
});

describe("explain", () => {
  const series = [500, 500, 560, 560, 560, 500];
  const at = (f: number) => detectAnomalies([sensor], temperature, std, { S1: series }, f)[0]!;
  it("says within range for normal sensors", () => expect(explain(at(0))).toContain("Within"));
  it("explains why a watched sensor is not flagged yet", () => {
    expect(explain(at(2))).toContain("not flagged yet");
  });
  it("mentions direction, size and persistence for anomalies", () => {
    const text = explain(at(4));
    expect(text).toContain("60 K above");
    expect(text).toContain("3 steps in a row");
  });
});
