import { explain, type AnomalyResult } from "../anomalies";

interface Props {
  results: AnomalyResult[];
  firstFlagged: Record<string, number | null>;   // sensor id -> first flagged time in seconds
  onSelect: (node: number) => void;
}

export default function AnomalyPanel({ results, firstFlagged, onSelect }: Props) {
  const flagged = results.filter((r) => r.anomalous);
  return (
    <section className="anomaly" aria-label="Sensor check">
      <p className="anomaly-head">
        Sensor check: {flagged.length === 0 ? "all sensors consistent with the model" : `${flagged.length} of ${results.length} sensors outside the expected range`}
      </p>
      <ul className="anomaly-list">
        {results.map((r) => {
          const first = firstFlagged[r.id];
          return (
            <li key={r.id} className={r.anomalous ? "arow bad" : "arow"}>
              <button type="button" className="arow-main" onClick={() => onSelect(r.node)}>
                <span className="chip-id">{r.id}</span>
                <span className="chip-label">{r.label}</span>
                <span className="chip-val">
                  {r.measured.toFixed(0)} K measured, {r.predicted.toFixed(0)} ± {r.std.toFixed(0)} K predicted
                </span>
                <span className={r.anomalous ? "pill pill-bad" : "pill pill-ok"}>{r.anomalous ? "Anomaly" : "Normal"}</span>
              </button>
              {r.anomalous && (
                <p className="arow-why">
                  {explain(r)}
                  {first != null && <> First flagged at {first.toFixed(1)} s.</>}
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
