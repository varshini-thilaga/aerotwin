import { describe, expect, it } from "vitest";
import { colorAt, rangeOf } from "./Colormap";

describe("colorAt", () => {
  it("clamps values outside the range", () => {
    expect(colorAt(-5, 0, 10)).toEqual(colorAt(0, 0, 10));
    expect(colorAt(99, 0, 10)).toEqual(colorAt(10, 0, 10));
  });
  it("returns different colours for cold and hot", () => {
    expect(colorAt(0, 0, 10)).not.toEqual(colorAt(10, 0, 10));
  });
  it("handles a zero-width range", () => {
    expect(colorAt(5, 5, 5)).toEqual(colorAt(0, 0, 10));
  });
});

describe("rangeOf", () => {
  it("finds min and max across frames", () => {
    expect(rangeOf([[3, 4], [1, 9]])).toEqual([1, 9]);
  });
});
