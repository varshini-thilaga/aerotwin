/** Sensor layout. PLACEHOLDER positions until the team provides the real sensor layout. Metres. */
export interface SensorDef {
  id: string;
  label: string;
  x: number;
  y: number;
}

export interface SnappedSensor extends SensorDef {
  node: number;   // mesh node the sensor reads from
}

export const PLACEHOLDER_SENSORS: SensorDef[] = [
  { id: "S1", label: "Leading edge", x: 0.0005, y: 0.0002 },
  { id: "S2", label: "Suction side, mid", x: 0.016, y: 0.0045 },
  { id: "S3", label: "Pressure side, mid", x: 0.016, y: -0.0027 },
  { id: "S4", label: "Trailing edge", x: 0.0475, y: 0.0003 },
];

/** Move each sensor onto its nearest mesh node so it always reads a real value. */
export function snapSensors(nodes: [number, number][], sensors: SensorDef[]): SnappedSensor[] {
  return sensors.map((s) => {
    let best = 0;
    let bestD = Infinity;
    nodes.forEach(([x, y], i) => {
      const d = (x - s.x) ** 2 + (y - s.y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    const [x, y] = nodes[best] ?? [s.x, s.y];
    return { ...s, node: best, x, y };
  });
}
