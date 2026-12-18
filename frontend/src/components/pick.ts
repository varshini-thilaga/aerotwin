/** Index of the mesh node closest to (x, y). Coordinates in metres. Returns -1 for an empty mesh. */
export function nearestNode(nodes: [number, number][], x: number, y: number): number {
  let best = -1;
  let bestD = Infinity;
  for (let i = 0; i < nodes.length; i++) {
    const [nx, ny] = nodes[i]!;
    const d = (nx - x) ** 2 + (ny - y) ** 2;
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}
