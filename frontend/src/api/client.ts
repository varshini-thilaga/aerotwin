/** Typed client for the AeroTwin REST contract (schema_version 1.0).
 *  Hand-written from the contract examples. When contracts/openapi.yaml is available, generate types with
 *  `npx openapi-typescript contracts/openapi.yaml -o src/api/schema.d.ts` and compare them with these. */
import type { RunRequest } from "./condition";
import type { MetricsPayload } from "../metricsTable";

export type FieldQuantity = "temperature" | "std" | "error" | "reliability" | "reference";

export interface RunCreated {
  run_id: string;
  status: string;
}

export interface ParamEstimate {
  name: string;
  value: number;
  ci_low: number;
  ci_high: number;
  converged: boolean;
}

export interface AnomalyFlag {
  id: string;
  hypothesis: string;
  hole?: string;
  x: number;
  y: number;
  z_score: number;
  likelihood_ratio: number;
  start_time: number;
  explanation: string;
}

export interface Placement {
  rank: number;
  x: number;
  y: number;
  score: number;
  expected_variance_reduction: number;
}

export interface Field {
  values: Float32Array;   // [nn], one value per mesh node
  time: number;           // seconds, from the X-Time header
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

const SUPPORTED_MAJOR = "1";

/** Throws if a payload carries a schema_version with a different major version. Missing is accepted. */
export function assertSchema(payload: unknown): void {
  const v = (payload as { schema_version?: unknown } | null)?.schema_version;
  if (typeof v === "string" && v.split(".")[0] !== SUPPORTED_MAJOR) {
    throw new ApiError(0, `Unsupported schema_version ${v}; this client supports ${SUPPORTED_MAJOR}.x`);
  }
}

/** Decodes a binary float32 array. Pass the node count to check the length. */
export function decodeField(buf: ArrayBuffer, expectedNodes?: number): Float32Array {
  if (buf.byteLength % 4 !== 0) throw new ApiError(0, "Field payload is not a float32 array");
  const values = new Float32Array(buf);
  if (expectedNodes != null && values.length !== expectedNodes) {
    throw new ApiError(0, `Field has ${values.length} values, expected ${expectedNodes}`);
  }
  return values;
}

type Fetcher = (input: string, init?: RequestInit) => Promise<Response>;

export function createClient(baseUrl: string, fetchImpl: Fetcher = (i, init) => fetch(i, init)) {
  const root = `${baseUrl.replace(/\/+$/, "")}/api/v1`;

  async function request(path: string, init?: RequestInit): Promise<Response> {
    let res: Response;
    try {
      res = await fetchImpl(`${root}${path}`, init);
    } catch (e) {
      throw new ApiError(0, `Could not reach the API: ${(e as Error).message}`);
    }
    if (!res.ok) throw new ApiError(res.status, `API error ${res.status} for ${path}`);
    return res;
  }

  async function json<T>(path: string, init?: RequestInit): Promise<T> {
    const body = (await (await request(path, init)).json()) as T;
    assertSchema(body);
    return body;
  }

  return {
    /** POST /runs */
    createRun(req: RunRequest): Promise<RunCreated> {
      return json<RunCreated>("/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      });
    },

    /** GET /runs/{id}/field?frame=&quantity= */
    async getField(runId: string, frame: number, quantity: FieldQuantity, expectedNodes?: number): Promise<Field> {
      const q = new URLSearchParams({ frame: String(frame), quantity });
      const res = await request(`/runs/${encodeURIComponent(runId)}/field?${q.toString()}`);
      const time = Number(res.headers.get("X-Time"));
      return { values: decodeField(await res.arrayBuffer(), expectedNodes), time: Number.isFinite(time) ? time : NaN };
    },

    /** GET /runs/{id}/anomalies */
    async getAnomalies(runId: string): Promise<AnomalyFlag[]> {
      const body = await json<{ flags: AnomalyFlag[] }>(`/runs/${encodeURIComponent(runId)}/anomalies`);
      return body.flags;
    },

    /** POST /runs/{id}/placement */
    async requestPlacement(runId: string, k: number): Promise<Placement[]> {
      const body = await json<{ recommendations: Placement[] }>(`/runs/${encodeURIComponent(runId)}/placement`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ k }),
      });
      return body.recommendations;
    },

    /** POST /runs/{id}/inverse */
    async requestInverse(runId: string): Promise<ParamEstimate[]> {
      const body = await json<{ params: ParamEstimate[] }>(`/runs/${encodeURIComponent(runId)}/inverse`, {
        method: "POST",
      });
      return body.params;
    },

    /** GET /metrics?model= */
    getMetrics(model = "all"): Promise<MetricsPayload> {
      const q = new URLSearchParams({ model });
      return json<MetricsPayload>(`/metrics?${q.toString()}`);
    },
  };
}

export type ApiClient = ReturnType<typeof createClient>;
