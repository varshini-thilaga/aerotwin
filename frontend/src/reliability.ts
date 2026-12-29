/** Reliability summary and uncertainty hotspots. Thresholds are placeholders until the model team calibrates them. */
export type Reliability = "high" | "medium" | "low";

export const THRESHOLDS_K = { high: 10, medium: 25 } as const;   // max std, Kelvin

export function reliabilityLevel(std: number[], t = THRESHOLDS_K): Reliability {
  let max = 0;
  for (const v of std) if (v > max) max = v;
  if (max < t.high) return "high";
  if (max < t.medium) return "medium";
  return "low";
}

/** Per-node reliability band using the same placeholder thresholds as the frame badge. */
export function nodeReliability(std: ArrayLike<number>, t = THRESHOLDS_K): Reliability[] {
  const out: Reliability[] = new Array(std.length);
  for (let i = 0; i < std.length; i++) {
    const v = std[i]!;
    out[i] = v < t.high ? "high" : v < t.medium ? "medium" : "low";
  }
  return out;
}

/** Boolean mask where true marks a low-reliability (red) node to fade when masking is enabled. */
export function lowReliabilityMask(std: ArrayLike<number>, t = THRESHOLDS_K): boolean[] {
  const out: boolean[] = new Array(std.length);
  for (let i = 0; i < std.length; i++) {
    out[i] = std[i]! >= t.medium;
  }
  return out;
}

export interface Hotspot {
  node: number;
  x: number;       // metres
  y: number;       // metres
  std: number;     // Kelvin
}

/** Top-N highest-uncertainty nodes, at least `minSeparation` metres apart so they do not cluster. */
export function findHotspots(
  nodes: [number, number][],
  std: number[],
  count = 3,
  minSeparation = 0.006,
): Hotspot[] {
  const order = std.map((_, i) => i).sort((a, b) => std[b]! - std[a]!);
  const picked: Hotspot[] = [];
  for (const i of order) {
    if (picked.length >= count) break;
    const [x, y] = nodes[i]!;
    const clear = picked.every((h) => Math.hypot(h.x - x, h.y - y) >= minSeparation);
    if (clear) picked.push({ node: i, x, y, std: std[i]! });
  }
  return picked;
}
