import { describe, expect, it, vi } from "vitest";
import { ApiError, assertSchema, createClient, decodeField } from "./client";
import { DEFAULT_CONDITION, buildRunRequest } from "./condition";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("decodeField", () => {
  it("decodes float32 values", () => {
    const buf = new Float32Array([1.5, 2.5, 3.5]).buffer;
    expect(Array.from(decodeField(buf, 3))).toEqual([1.5, 2.5, 3.5]);
  });
  it("rejects a wrong node count", () => {
    expect(() => decodeField(new Float32Array(2).buffer, 3)).toThrow(ApiError);
  });
  it("rejects a payload that is not float32 sized", () => {
    expect(() => decodeField(new ArrayBuffer(7))).toThrow(ApiError);
  });
});

describe("assertSchema", () => {
  it("accepts 1.x and missing versions", () => {
    expect(() => assertSchema({ schema_version: "1.3" })).not.toThrow();
    expect(() => assertSchema({})).not.toThrow();
  });
  it("rejects a different major version", () => {
    expect(() => assertSchema({ schema_version: "2.0" })).toThrow(ApiError);
  });
});

describe("createClient", () => {
  it("POSTs the run request to /api/v1/runs", async () => {
    const f = vi.fn().mockResolvedValue(jsonResponse({ run_id: "r_0042", status: "queued" }));
    const client = createClient("http://api.test/", f);
    const res = await client.createRun(buildRunRequest("blade_v1", DEFAULT_CONDITION));
    expect(res).toEqual({ run_id: "r_0042", status: "queued" });
    const [url, init] = f.mock.calls[0]!;
    expect(url).toBe("http://api.test/api/v1/runs");
    expect(init.method).toBe("POST");
    const sent = JSON.parse(init.body as string);
    expect(Object.keys(sent)).toEqual(["schema_version", "mesh_id", "condition", "model"]);
    expect(Object.keys(sent.condition)).toEqual(["t_gas_peak_K", "h_scale", "ramp_s"]);
  });

  it("reads a field and the X-Time header", async () => {
    const body = new Float32Array([300, 310]).buffer;
    const f = vi.fn().mockResolvedValue(new Response(body, { status: 200, headers: { "X-Time": "3.75" } }));
    const client = createClient("", f);
    const field = await client.getField("r_0042", 15, "temperature", 2);
    expect(field.time).toBe(3.75);
    expect(Array.from(field.values)).toEqual([300, 310]);
    expect(f.mock.calls[0]![0]).toBe("/api/v1/runs/r_0042/field?frame=15&quantity=temperature");
  });

  it("returns the flags list from /anomalies", async () => {
    const flag = { id: "a1", hypothesis: "cooling_degradation", x: 0.018, y: 0.002, z_score: 5.1,
      likelihood_ratio: 42, start_time: 8, explanation: "test" };
    const f = vi.fn().mockResolvedValue(jsonResponse({ flags: [flag] }));
    const flags = await createClient("", f).getAnomalies("r_1");
    expect(flags).toEqual([flag]);
  });

  it("sends k to /placement and returns the recommendations", async () => {
    const rec = { rank: 1, x: 0.021, y: -0.003, score: 12.4, expected_variance_reduction: 0.31 };
    const f = vi.fn().mockResolvedValue(jsonResponse({ recommendations: [rec] }));
    const out = await createClient("", f).requestPlacement("r_1", 4);
    expect(out).toEqual([rec]);
    expect(JSON.parse(f.mock.calls[0]![1].body as string)).toEqual({ k: 4 });
  });

  it("POSTs to /inverse and returns parameter estimates", async () => {
    const param = { name: "k", value: 17.8, ci_low: 15.9, ci_high: 19.5, converged: true };
    const f = vi.fn().mockResolvedValue(jsonResponse({ params: [param] }));
    const out = await createClient("http://api.test", f).requestInverse("r_0042");
    expect(out).toEqual([param]);
    expect(f.mock.calls[0]![0]).toBe("http://api.test/api/v1/runs/r_0042/inverse");
    expect(f.mock.calls[0]![1].method).toBe("POST");
  });

  it("GETs /metrics with the model query parameter", async () => {
    const payload = { schema_version: "1.0", rows: [] };
    const f = vi.fn().mockResolvedValue(jsonResponse(payload));
    const out = await createClient("http://api.test", f).getMetrics("all");
    expect(out).toEqual(payload);
    expect(f.mock.calls[0]![0]).toBe("http://api.test/api/v1/metrics?model=all");
  });

  it("throws ApiError with the status on HTTP errors", async () => {
    const f = vi.fn().mockResolvedValue(jsonResponse({}, 404));
    await expect(createClient("", f).getAnomalies("nope")).rejects.toMatchObject({ name: "ApiError", status: 404 });
  });

  it("wraps network failures in ApiError", async () => {
    const f = vi.fn().mockRejectedValue(new Error("offline"));
    await expect(createClient("", f).getAnomalies("r_1")).rejects.toBeInstanceOf(ApiError);
  });

  it("rejects responses with an unsupported schema version", async () => {
    const f = vi.fn().mockResolvedValue(jsonResponse({ schema_version: "2.0", run_id: "r", status: "queued" }));
    await expect(createClient("", f).createRun(buildRunRequest("m", DEFAULT_CONDITION))).rejects.toBeInstanceOf(ApiError);
  });
});
