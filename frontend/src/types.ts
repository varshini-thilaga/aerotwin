/** Mirrors the fixture / API payload (schema_version 1.0). SI units: metres, seconds, Kelvin. */
export interface BladeData {
  schema_version: string;
  mesh_id: string;
  nodes: [number, number][];        // [nn][x, y] metres
  triangles: [number, number, number][];
  boundary_edges: [number, number][];
  boundary_tags: string[];
  times: number[];                  // [nt] seconds
  temperature: number[][];          // [nt][nn] Kelvin
  std: number[][];                  // [nt][nn] Kelvin
  condition?: { t_gas_peak_K: number; h_scale: number; ramp_s: number };  // operating condition of this run
  sensors?: { id: string; label: string; x: number; y: number }[];  // sensor layout (metres)
  measurements?: Record<string, number[]>;  // sensor id -> [nt] measured Kelvin
  reference?: number[][];           // [nt][nn] Kelvin, optional reference (ground truth) field
  synthetic?: boolean;
}

export type Layer = "temperature" | "std" | "error";

export type ViewMode = "single" | "compare";
