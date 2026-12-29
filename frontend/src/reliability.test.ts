import { describe, expect, it } from "vitest";
import { findHotspots, lowReliabilityMask, nodeReliability, reliabilityLevel } from "./reliability";

describe("reliabilityLevel", () => {
  it("is high for small uncertainty", () => expect(reliabilityLevel([1, 5, 9])).toBe("high"));
  it("is medium in the middle band", () => expect(reliabilityLevel([2, 15])).toBe("medium"));
  it("is low for large uncertainty", () => expect(reliabilityLevel([2, 40])).toBe("low"));
  it("is high for an empty field", () => expect(reliabilityLevel([])).toBe("high"));
});

describe("nodeReliability and lowReliabilityMask", () => {
  it("classifies each node against thresholds", () => {
    expect(nodeReliability([0, 9.9, 10, 24.9, 25, 40])).toEqual([
      "high",
      "high",
      "medium",
      "medium",
      "low",
      "low",
    ]);
  });
  it("masks only nodes at or above the medium threshold", () => {
    expect(lowReliabilityMask([5, 15, 25, 30])).toEqual([false, false, true, true]);
  });
});

describe("findHotspots", () => {
  const nodes: [number, number][] = [[0, 0], [0.001, 0], [0.02, 0], [0.04, 0]];
  const std = [10, 9, 8, 7];
  it("returns the highest-std nodes first", () => {
    expect(findHotspots(nodes, std, 1)[0]!.node).toBe(0);
  });
  it("skips nodes too close to an already picked hotspot", () => {
    const h = findHotspots(nodes, std, 3, 0.006);
    expect(h.map((x) => x.node)).toEqual([0, 2, 3]);
  });
  it("never returns more than requested", () => {
    expect(findHotspots(nodes, std, 2).length).toBe(2);
  });
});
