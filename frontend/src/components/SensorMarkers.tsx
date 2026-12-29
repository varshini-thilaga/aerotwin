import type { RecommendedSensor } from "../placement";
import type { SnappedSensor } from "../sensors";

interface Props {
  sensors: SnappedSensor[];
  recommended: RecommendedSensor[];
  values: ArrayLike<number>;  // current frame values per node
  unit: string;
  selected: number | null;
  onSelect: (node: number) => void;
  showRecommended: boolean;
  k: number;
  onKChange: (k: number) => void;
  onRecommend: () => void;
  onClearRecommended: () => void;
  busy?: boolean;
  statusNote?: string | null;
}

/** Displays existing and recommended sensor chips with click-to-inspect and placement controls. */
export default function SensorMarkers({
  sensors,
  recommended,
  values,
  unit,
  selected,
  onSelect,
  showRecommended,
  k,
  onKChange,
  onRecommend,
  onClearRecommended,
  busy = false,
  statusNote = null,
}: Props) {
  const isLocal = recommended.some((r) => r.source === "local_placeholder");

  return (
    <section className="sensor-markers" aria-label="Existing and recommended sensors">
      <div className="sensors">
        {sensors.map((s) => (
          <button
            key={s.id}
            type="button"
            className={selected === s.node ? "chip active" : "chip"}
            onClick={() => onSelect(s.node)}
            title={`${s.label}, node ${s.node}`}
          >
            <span className="chip-id">{s.id}</span>
            <span className="chip-label">{s.label}</span>
            <span className="chip-val">{values[s.node]?.toFixed(0) ?? "-"} {unit}</span>
          </button>
        ))}
        <span className="hint">Placeholder sensor positions</span>
      </div>

      <div className="placement-bar">
        <label>
          Add sensors (k)
          <select value={k} onChange={(e) => onKChange(Number(e.target.value))}>
            <option value={1}>1</option>
            <option value={2}>2</option>
            <option value={3}>3</option>
            <option value={4}>4</option>
          </select>
        </label>
        <button type="button" onClick={onRecommend} disabled={busy}>
          {busy ? "Computing…" : "Recommend sensors"}
        </button>
        {recommended.length > 0 && (
          <button type="button" onClick={onClearRecommended}>
            Clear recommendations
          </button>
        )}
        {statusNote && <span className="hint" role="status">{statusNote}</span>}
      </div>

      {showRecommended && recommended.length > 0 && (
        <div className="sensors" aria-label="Recommended sensor placements">
          {recommended.map((r) => (
            <button
              key={`R${r.rank}`}
              type="button"
              className={selected === r.node ? "chip chip-rec active" : "chip chip-rec"}
              onClick={() => onSelect(r.node)}
              title={`Recommended #${r.rank} at node ${r.node} (${(r.x * 1000).toFixed(1)} mm, ${(r.y * 1000).toFixed(1)} mm)`}
            >
              <span className="chip-id">R{r.rank}</span>
              <span className="chip-label">
                ({(r.x * 1000).toFixed(1)}, {(r.y * 1000).toFixed(1)}) mm
              </span>
              <span className="chip-val">
                −{(r.expected_variance_reduction * 100).toFixed(1)}% var
              </span>
            </button>
          ))}
          {isLocal && (
            <span className="hint">Local greedy-variance placeholder (not live ensemble placement)</span>
          )}
        </div>
      )}
    </section>
  );
}
