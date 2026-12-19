import { describe, expect, it } from "vitest";
import { snapSensors } from "./sensors";

const nodes: [number, number][] = [[0, 0], [0.01, 0], [0.01, 0.005]];

describe("snapSensors", () => {
  it("snaps each sensor to the nearest node", () => {
    const [a, b] = snapSensors(nodes, [
      { id: "A", label: "a", x: 0.009, y: 0.0001 },
      { id: "B", label: "b", x: 0.011, y: 0.004 },
    ]);
    expect(a!.node).toBe(1);
    expect(b!.node).toBe(2);
  });
  it("moves the sensor onto the node position", () => {
    const [a] = snapSensors(nodes, [{ id: "A", label: "a", x: 0.0004, y: 0.0003 }]);
    expect([a!.x, a!.y]).toEqual([0, 0]);
  });
  it("keeps id and label", () => {
    const [a] = snapSensors(nodes, [{ id: "S9", label: "test", x: 0, y: 0 }]);
    expect(a!.id).toBe("S9");
    expect(a!.label).toBe("test");
  });
});
