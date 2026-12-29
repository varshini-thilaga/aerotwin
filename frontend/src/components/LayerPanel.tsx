import type { Layer, ViewMode } from "../types";

export interface Overlays {
  sensors: boolean;
  boundaries: boolean;
  hotspots: boolean;
  recommended: boolean;
}

interface Props {
  layer: Layer;
  onLayer: (l: Layer) => void;
  overlays: Overlays;
  onOverlays: (o: Overlays) => void;
  extruded: boolean;
  onExtruded: (v: boolean) => void;
  fixedRange: boolean;
  onFixedRange: (v: boolean) => void;
  maskLowReliability: boolean;
  onMaskLowReliability: (v: boolean) => void;
  view: ViewMode;
  onView: (v: ViewMode) => void;
  canCompare: boolean;
}

export default function LayerPanel(p: Props) {
  return (
    <section className="controls" aria-label="Layers and display options">
      <label>
        View
        <select value={p.view} onChange={(e) => p.onView(e.target.value as ViewMode)}>
          <option value="single">Single field</option>
          <option value="compare" disabled={!p.canCompare}>Compare with reference</option>
        </select>
      </label>
      <label>
        Field layer
        <select value={p.layer} onChange={(e) => p.onLayer(e.target.value as Layer)}>
          <option value="temperature">Temperature</option>
          <option value="std">Uncertainty (std)</option>
          <option value="error" disabled={!p.canCompare}>Error vs reference</option>
        </select>
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={p.overlays.sensors}
          onChange={(e) => p.onOverlays({ ...p.overlays, sensors: e.target.checked })}
        />
        Sensors
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={p.overlays.recommended}
          onChange={(e) => p.onOverlays({ ...p.overlays, recommended: e.target.checked })}
        />
        Recommended sensors
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={p.overlays.hotspots}
          onChange={(e) => p.onOverlays({ ...p.overlays, hotspots: e.target.checked })}
        />
        Uncertainty hotspots
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={p.maskLowReliability}
          onChange={(e) => p.onMaskLowReliability(e.target.checked)}
        />
        Mask low reliability
      </label>
      <label className="check">
        <input
          type="checkbox"
          checked={p.overlays.boundaries}
          onChange={(e) => p.onOverlays({ ...p.overlays, boundaries: e.target.checked })}
        />
        Boundary edges
      </label>
      <label className="check">
        <input type="checkbox" checked={p.extruded} onChange={(e) => p.onExtruded(e.target.checked)} />
        Extrude
      </label>
      <label className="check">
        <input type="checkbox" checked={p.fixedRange} onChange={(e) => p.onFixedRange(e.target.checked)} />
        Fixed colour range
      </label>
    </section>
  );
}
