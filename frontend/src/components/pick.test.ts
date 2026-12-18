import { describe, expect, it } from "vitest";
import { nearestNode } from "./pick";

const nodes: [number, number][] = [[0, 0], [1, 0], [0, 1], [1, 1]];

describe("nearestNode", () => {
  it("finds the closest node", () => {
    expect(nearestNode(nodes, 0.9, 0.1)).toBe(1);
    expect(nearestNode(nodes, 0.1, 0.8)).toBe(2);
  });
  it("returns the exact node when on top of it", () => {
    expect(nearestNode(nodes, 1, 1)).toBe(3);
  });
  it("returns -1 for an empty mesh", () => {
    expect(nearestNode([], 0, 0)).toBe(-1);
  });
});
