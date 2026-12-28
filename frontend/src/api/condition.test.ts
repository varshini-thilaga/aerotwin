import { describe, expect, it } from "vitest";
import {
  DEFAULT_CONDITION, buildRunRequest, clampCondition, sameCondition, validateCondition,
} from "./condition";

describe("validateCondition", () => {
  it("accepts the default condition", () => expect(validateCondition(DEFAULT_CONDITION)).toEqual([]));
  it("reports out-of-range fields", () => {
    expect(validateCondition({ ...DEFAULT_CONDITION, t_gas_peak_K: 2000, ramp_s: 1 })).toEqual(["t_gas_peak_K", "ramp_s"]);
  });
  it("rejects NaN", () => {
    expect(validateCondition({ ...DEFAULT_CONDITION, h_scale: NaN })).toEqual(["h_scale"]);
  });
});

describe("clampCondition", () => {
  it("pulls values back into range", () => {
    const c = clampCondition({ t_gas_peak_K: 5000, h_scale: 0, ramp_s: 20 });
    expect(c.t_gas_peak_K).toBe(1600);
    expect(c.h_scale).toBe(0.6);
  });
  it("falls back to the default for NaN", () => {
    expect(clampCondition({ ...DEFAULT_CONDITION, ramp_s: NaN }).ramp_s).toBe(DEFAULT_CONDITION.ramp_s);
  });
});

describe("buildRunRequest", () => {
  it("matches the contract keys", () => {
    const r = buildRunRequest("blade_v1", DEFAULT_CONDITION);
    expect(r.schema_version).toBe("1.0");
    expect(r.mesh_id).toBe("blade_v1");
    expect(Object.keys(r.condition)).toEqual(["t_gas_peak_K", "h_scale", "ramp_s"]);
    expect(r.model).toBe("ensemble_adaptive");
  });
});

describe("sameCondition", () => {
  it("compares all three parameters", () => {
    expect(sameCondition(DEFAULT_CONDITION, { ...DEFAULT_CONDITION })).toBe(true);
    expect(sameCondition(DEFAULT_CONDITION, { ...DEFAULT_CONDITION, ramp_s: 21 })).toBe(false);
  });
});
