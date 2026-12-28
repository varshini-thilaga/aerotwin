import { COLUMNS, bestPerColumn, formatValue, type MetricsPayload } from "../metricsTable";

interface Props {
  data: MetricsPayload;
}

export default function MetricsPanel({ data }: Props) {
  const best = bestPerColumn(data.rows);
  return (
    <section className="metrics-panel" aria-label="Model comparison">
      {data.placeholder && (
        <p className="warn">Illustrative placeholder values, not experiment results. Do not quote them.</p>
      )}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Model</th>
              {COLUMNS.map((c) => (
                <th key={c.key} scope="col">
                  {c.label}{c.unit ? ` (${c.unit})` : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((r) => (
              <tr key={r.model}>
                <th scope="row">{r.label}</th>
                {COLUMNS.map((c) => (
                  <td key={c.key} className={best[c.key]?.includes(r.model) ? "best" : undefined}>
                    {formatValue(r.values[c.key], c.digits)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">Bold marks the best model per column. For coverage, best means closest to 0.90.</p>
    </section>
  );
}
