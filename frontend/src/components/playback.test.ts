import { describe, expect, it } from "vitest";
import { frameIntervalMs, nextFrame } from "./playback";

describe("nextFrame", () => {
  it("advances by one", () => expect(nextFrame(3, 10)).toBe(4));
  it("wraps after the last frame", () => expect(nextFrame(9, 10)).toBe(0));
  it("stays at 0 for a single frame", () => expect(nextFrame(0, 1)).toBe(0));
});

describe("frameIntervalMs", () => {
  it("gets shorter at higher speed", () => {
    expect(frameIntervalMs(2)).toBeLessThan(frameIntervalMs(1));
  });
});
