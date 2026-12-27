import { explain, type AnomalyResult } from "../anomalies";

interface Props {
  results: AnomalyResult[];
  firstFlagged: Record<string, number | null>;   // sensor id -> first flagged time in seconds
  onSelect: (node: number) => void;
}

export default function AnomalyPanel({ results, firstFlagged, onSelect }: Props) {
  const flagged = results.filter((r) => r.anomalous);
  const watching = results.filter((r) => r.status === "watching");
  return (
    <section className="anomaly" aria-label="Sensor check">
      <p className="anomaly-head" aria-live="polite">
        Sensor check:{" "}
        {flagged.length > 0
          ? `${flagged.length} of ${results.length} sensors outside the expected range`
          : watching.length > 0
            ? `${watching.length} sensor being watched, not flagged yet`
            : "all sensors consistent with the model"}
      </p>
      <ul className="anomaly-list">
        {results.map((r) => {
          const first = firstFlagged[r.id];
          return (
            <li key={r.id} className={r.anomalous ? "arow bad" : r.status === "watching" ? "arow watch" : "arow"}>
              <button type="button" className="arow-main" onClick={() => onSelect(r.node)}>
                <span className="chip-id">{r.id}</span>
                <span className="chip-label">{r.label}</span>
                <span className="chip-val">
                  {r.measured.toFixed(0)} K measured, {r.predicted.toFixed(0)} ± {r.std.toFixed(0)} K predicted
                </span>
                <span className={`pill pill-${r.status}`}>{r.status === "anomaly" ? "Anomaly" : r.status === "watching" ? "Watching" : "Normal"}</span>
              </button>
              {r.status !== "normal" && (
                <p className="arow-why">
                  {explain(r)}
                  {r.anomalous && first != null && <> Began at {first.toFixed(1)} s.</>}
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
