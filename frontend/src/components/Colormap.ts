/** Shared colour scale. One instance of the scale is used by every layer so colours mean the same thing. */
export type RGB = [number, number, number];

const STOPS: { at: number; rgb: RGB }[] = [
  { at: 0.0, rgb: [0.05, 0.1, 0.35] },
  { at: 0.25, rgb: [0.1, 0.45, 0.65] },
  { at: 0.5, rgb: [0.95, 0.85, 0.45] },
  { at: 0.75, rgb: [0.93, 0.45, 0.15] },
  { at: 1.0, rgb: [0.55, 0.05, 0.1] },
];

export function colorAt(value: number, min: number, max: number): RGB {
  const span = max - min;
  const u = span > 0 ? Math.min(1, Math.max(0, (value - min) / span)) : 0;
  for (let i = 1; i < STOPS.length; i++) {
    const hi = STOPS[i]!;
    if (u <= hi.at) {
      const lo = STOPS[i - 1]!;
      const f = (u - lo.at) / (hi.at - lo.at);
      return [
        lo.rgb[0] + f * (hi.rgb[0] - lo.rgb[0]),
        lo.rgb[1] + f * (hi.rgb[1] - lo.rgb[1]),
        lo.rgb[2] + f * (hi.rgb[2] - lo.rgb[2]),
      ];
    }
  }
  return STOPS[STOPS.length - 1]!.rgb;
}

/** CSS gradient string for the colour bar. */
export function cssGradient(): string {
  const parts = STOPS.map((s) => {
    const [r, g, b] = s.rgb.map((c) => Math.round(c * 255));
    return `rgb(${r},${g},${b}) ${s.at * 100}%`;
  });
  return `linear-gradient(to right, ${parts.join(", ")})`;
}

/** Min/max over one or many frames. Pass all frames for a fixed range across time. */
export function rangeOf(frames: number[][]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const f of frames) {
    for (const v of f) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return [lo, hi];
}
