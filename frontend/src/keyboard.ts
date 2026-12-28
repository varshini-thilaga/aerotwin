/** Keyboard shortcuts for the time slider. Pure, so it can be tested without a browser. */
export type KeyAction = "toggle" | "next" | "prev" | "first" | "last";

interface Target {
  tagName?: string;
  isContentEditable?: boolean;
}

/** Maps a key press to a playback action, or null when the key should be left alone. */
export function keyAction(key: string, target: Target | null, hasModifier = false): KeyAction | null {
  if (hasModifier) return null;
  const tag = target?.tagName?.toUpperCase();
  if (target?.isContentEditable || tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return null;

  let action: KeyAction | null = null;
  switch (key) {
    case " ":
    case "k":
      action = "toggle";
      break;
    case "ArrowRight":
    case "l":
      action = "next";
      break;
    case "ArrowLeft":
    case "j":
      action = "prev";
      break;
    case "Home":
      action = "first";
      break;
    case "End":
      action = "last";
      break;
  }
  // a focused button already uses Space and Enter itself
  if (action === "toggle" && tag === "BUTTON") return null;
  return action;
}

/** New frame index after a step action. Clamped to the valid range, no wrapping. */
export function stepFrame(action: KeyAction, frame: number, frameCount: number): number {
  const last = Math.max(frameCount - 1, 0);
  switch (action) {
    case "next": return Math.min(frame + 1, last);
    case "prev": return Math.max(frame - 1, 0);
    case "first": return 0;
    case "last": return last;
    default: return frame;
  }
}
