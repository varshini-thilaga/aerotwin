/** Binary float32 frame buffer for smooth scrubbing and API frame caching. */

export class FrameBuffer {
  private readonly frames: Float32Array[];

  constructor(frames: ArrayLike<number>[]) {
    this.frames = frames.map((f) => Float32Array.from(f));
  }

  get frameCount(): number {
    return this.frames.length;
  }

  get nodeCount(): number {
    return this.frames[0]?.length ?? 0;
  }

  getFrame(index: number): Float32Array {
    if (this.frames.length === 0) return new Float32Array(0);
    const clamped = Math.max(0, Math.min(this.frames.length - 1, Math.trunc(index)));
    return this.frames[clamped]!;
  }

  setFrame(index: number, values: Float32Array): void {
    if (index < 0 || index >= this.frames.length) return;
    this.frames[index] = values;
  }

  /** Total byte size allocated across all preloaded float32 frames. */
  get byteLength(): number {
    let total = 0;
    for (const f of this.frames) total += f.byteLength;
    return total;
  }

  /** Global min and max across all frames in the buffer. */
  range(): [number, number] {
    let min = Infinity;
    let max = -Infinity;
    for (const f of this.frames) {
      for (let i = 0; i < f.length; i++) {
        const v = f[i]!;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    return Number.isFinite(min) ? [min, max] : [0, 1];
  }
}

/** Computes |prediction - reference| frames packed as float32 arrays. */
export function buildErrorBuffer(prediction: FrameBuffer, reference: FrameBuffer): FrameBuffer {
  const nt = Math.min(prediction.frameCount, reference.frameCount);
  const out: Float32Array[] = [];
  for (let t = 0; t < nt; t++) {
    const p = prediction.getFrame(t);
    const r = reference.getFrame(t);
    const n = Math.min(p.length, r.length);
    const err = new Float32Array(n);
    for (let i = 0; i < n; i++) err[i] = Math.abs(p[i]! - r[i]!);
    out.push(err);
  }
  return new FrameBuffer(out);
}
