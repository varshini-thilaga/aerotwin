import { describe, expect, it } from "vitest";
import { keyAction, stepFrame } from "./keyboard";

describe("keyAction", () => {
  it("maps the documented keys", () => {
    expect(keyAction(" ", null)).toBe("toggle");
    expect(keyAction("ArrowRight", null)).toBe("next");
    expect(keyAction("ArrowLeft", null)).toBe("prev");
    expect(keyAction("Home", null)).toBe("first");
    expect(keyAction("End", null)).toBe("last");
  });
  it("supports j, k, l as alternatives", () => {
    expect(keyAction("k", null)).toBe("toggle");
    expect(keyAction("l", null)).toBe("next");
    expect(keyAction("j", null)).toBe("prev");
  });
  it("ignores other keys", () => expect(keyAction("a", null)).toBeNull());
  it("ignores keys typed into form fields", () => {
    expect(keyAction("ArrowRight", { tagName: "INPUT" })).toBeNull();
    expect(keyAction(" ", { tagName: "SELECT" })).toBeNull();
    expect(keyAction("k", { tagName: "textarea" })).toBeNull();
    expect(keyAction("j", { isContentEditable: true })).toBeNull();
  });
  it("leaves Space to a focused button but allows arrows", () => {
    expect(keyAction(" ", { tagName: "BUTTON" })).toBeNull();
    expect(keyAction("ArrowRight", { tagName: "BUTTON" })).toBe("next");
  });
  it("ignores shortcuts with modifier keys", () => {
    expect(keyAction("ArrowRight", null, true)).toBeNull();
  });
});

describe("stepFrame", () => {
  it("steps forward and back", () => {
    expect(stepFrame("next", 3, 10)).toBe(4);
    expect(stepFrame("prev", 3, 10)).toBe(2);
  });
  it("clamps at the ends without wrapping", () => {
    expect(stepFrame("next", 9, 10)).toBe(9);
    expect(stepFrame("prev", 0, 10)).toBe(0);
  });
  it("jumps to the first and last frame", () => {
    expect(stepFrame("first", 5, 10)).toBe(0);
    expect(stepFrame("last", 5, 10)).toBe(9);
  });
  it("is safe with no frames", () => expect(stepFrame("last", 0, 0)).toBe(0));
});
