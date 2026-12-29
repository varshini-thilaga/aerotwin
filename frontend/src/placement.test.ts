import { describe, expect, it } from "vitest";
import { recommendLocalSensors, snapPlacements } from "./placement";

describe("recommendLocalSensors", () => {
  const nodes: [number, number][] = [
    [0.0, 0.0],
    [0.002, 0.0],
    [0.015, 0.0],
    [0.030, 0.0],
    [0.045, 0.0],
  ];
  // variance proxy: node 0 highest, node 1 close to node 0, node 4 second clear, node 2 third
  const stdFrames = [
    [30, 29, 18, 12, 24],
    [30, 29, 18, 12, 24],
  ];

  it("excludes existing sensors and enforces minimum separation", () => {
    const existing = [{ node: 0, x: 0.0, y: 0.0 }];
    const recs = recommendLocalSensors(nodes, stdFrames, existing, 3, 0.006);
    expect(recs.map((r) => r.node)).toEqual([4, 2, 3]);
    expect(recs.map((r) => r.rank)).toEqual([1, 2, 3]);
    expect(recs.every((r) => r.source === "local_placeholder")).toBe(true);
  });

  it("returns empty array when k <= 0 or no data", () => {
    expect(recommendLocalSensors(nodes, stdFrames, [], 0)).toEqual([]);
    expect(recommendLocalSensors([], stdFrames, [], 2)).toEqual([]);
    expect(recommendLocalSensors(nodes, [], [], 2)).toEqual([]);
  });

  it("computes bounded expected_variance_reduction", () => {
    const recs = recommendLocalSensors(nodes, stdFrames, [], 2, 0.006);
    for (const r of recs) {
      expect(r.expected_variance_reduction).toBeGreaterThan(0);
      expect(r.expected_variance_reduction).toBeLessThanOrEqual(1);
      expect(r.score).toBeGreaterThan(0);
    }
  });
});

describe("snapPlacements", () => {
  it("snaps API placement coordinates to nearest mesh node", () => {
    const nodes: [number, number][] = [[0, 0], [0.02, 0.0], [0.04, 0.0]];
    const snapped = snapPlacements(nodes, [
      { rank: 1, x: 0.019, y: 0.001, score: 12.4, expected_variance_reduction: 0.31 },
    ]);
    expect(snapped[0]!.node).toBe(1);
    expect(snapped[0]!.source).toBe("api");
    expect(snapped[0]!.x).toBe(0.02);
  });
});
