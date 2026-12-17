/** Pure playback helpers (kept separate from React so they are easy to test). */
export const SPEEDS = [0.5, 1, 2, 4] as const;
export type Speed = (typeof SPEEDS)[number];

const BASE_FPS = 6; // frames per second at 1x

/** Milliseconds between frames for a given speed multiplier. */
export function frameIntervalMs(speed: number): number {
  return 1000 / (BASE_FPS * speed);
}

/** Next frame index. Wraps to 0 after the last frame. */
export function nextFrame(frame: number, frameCount: number): number {
  if (frameCount <= 1) return 0;
  return frame >= frameCount - 1 ? 0 : frame + 1;
}
