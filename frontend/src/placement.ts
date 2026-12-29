/** Local fallback sensor-placement recommender (greedy time-averaged variance) for fixture mode.
 *  When a live backend run is active, SensorMarkers uses POST /api/v1/runs/{id}/placement instead.
 *  All local scores are illustrative placeholders until P2's ensemble-conditional-variance service is wired in. */
import type { Placement } from "./api/client";
import type { SnappedSensor } from "./sensors";

export interface RecommendedSensor extends Placement {
  node: number;
  source: "api" | "local_placeholder";
}

/** Snap API placement coordinates onto the nearest mesh node so clicking opens PointProbe. */
export function snapPlacements(
  nodes: [number, number][],
  placements: Placement[],
  source: "api" | "local_placeholder" = "api",
): RecommendedSensor[] {
  return placements.map((p) => {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < nodes.length; i++) {
      const [x, y] = nodes[i]!;
      const d = (x - p.x) ** 2 + (y - p.y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    const [x, y] = nodes[best] ?? [p.x, p.y];
    return { ...p, x, y, node: best, source };
  });
}

/** Greedy variance-based placement on the fixture std field, keeping minSeparation from existing and picked sensors. */
export function recommendLocalSensors(
  nodes: [number, number][],
  stdFrames: number[][],
  existing: Pick<SnappedSensor, "x" | "y" | "node">[],
  k = 3,
  minSeparation = 0.006,
): RecommendedSensor[] {
  const nn = nodes.length;
  const nt = stdFrames.length;
  if (nn === 0 || nt === 0 || k <= 0) return [];

  // Time-averaged variance (std^2) per node as a score proxy
  const score = new Float64Array(nn);
  let totalVar = 0;
  for (let t = 0; t < nt; t++) {
    const frame = stdFrames[t]!;
    for (let i = 0; i < nn; i++) {
      const v = frame[i] ?? 0;
      score[i] = score[i]! + (v * v) / nt;
    }
  }
  for (let i = 0; i < nn; i++) totalVar += score[i]!;
  if (totalVar <= 0) totalVar = 1;

  const takenNodes = new Set(existing.map((s) => s.node));
  const blockedPts: { x: number; y: number }[] = existing.map((s) => ({ x: s.x, y: s.y }));
  const order = Array.from({ length: nn }, (_, i) => i).sort((a, b) => score[b]! - score[a]!);

  const picked: RecommendedSensor[] = [];
  for (const idx of order) {
    if (picked.length >= k) break;
    if (takenNodes.has(idx)) continue;
    const [x, y] = nodes[idx]!;
    const clear = blockedPts.every((p) => Math.hypot(p.x - x, p.y - y) >= minSeparation);
    if (!clear) continue;
    const s = score[idx]!;
    picked.push({
      rank: picked.length + 1,
      x,
      y,
      node: idx,
      score: s,
      expected_variance_reduction: Math.min(1, s / totalVar),
      source: "local_placeholder",
    });
    takenNodes.add(idx);
    blockedPts.push({ x, y });
  }
  return picked;
}
