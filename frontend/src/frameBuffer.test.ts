import { describe, expect, it } from "vitest";
import { FrameBuffer, buildErrorBuffer } from "./frameBuffer";

describe("FrameBuffer", () => {
  it("packs frames as Float32Array and computes byte length", () => {
    const buf = new FrameBuffer([
      [300, 310, 320],
      [305, 315, 330],
    ]);
    expect(buf.frameCount).toBe(2);
    expect(buf.nodeCount).toBe(3);
    expect(buf.byteLength).toBe(2 * 3 * 4);
    expect(buf.getFrame(0)).toBeInstanceOf(Float32Array);
    expect(buf.range()).toEqual([300, 330]);
  });

  it("clamps out-of-range frame indices", () => {
    const buf = new FrameBuffer([[10], [20]]);
    expect(buf.getFrame(-3)[0]).toBe(10);
    expect(buf.getFrame(99)[0]).toBe(20);
  });

  it("returns [0, 1] range for empty buffers", () => {
    const buf = new FrameBuffer([]);
    expect(buf.range()).toEqual([0, 1]);
    expect(buf.getFrame(0).length).toBe(0);
  });

  it("builds an absolute error buffer from prediction and reference", () => {
    const pred = new FrameBuffer([[100, 120], [150, 140]]);
    const ref = new FrameBuffer([[105, 110], [150, 130]]);
    const err = buildErrorBuffer(pred, ref);
    expect(Array.from(err.getFrame(0))).toEqual([5, 10]);
    expect(Array.from(err.getFrame(1))).toEqual([0, 10]);
  });
});
