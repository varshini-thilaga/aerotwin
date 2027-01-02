import type { ParamEstimate } from "../api/client";
import { intervalPosition, metaForParam, paramRelativeError } from "../inverse";

interface Props {
  params: ParamEstimate[];
  truth?: Record<string, number>;
  placeholder?: boolean;
  busy?: boolean;
  statusNote?: string | null;
  onRun: () => void;
}

/** Displays estimated thermal parameters (k, h multipliers) with confidence intervals and convergence pills. */
export default function InversePanel({
  params,
  truth,
  placeholder = false,
  busy = false,
  statusNote = null,
  onRun,
}: Props) {
  return (
    <section className="inverse-panel" aria-label="Inverse parameter estimation">
      <div className="inverse-head">
        <button type="button" onClick={onRun} disabled={busy}>
          {busy ? "Estimating…" : "Run inverse estimation"}
        </button>
        {statusNote && <span className="hint" role="status">{statusNote}</span>}
      </div>

      {placeholder && params.length > 0 && (
        <p className="warn">Illustrative placeholder estimates from the API contract example, not model output.</p>
      )}

      {params.length > 0 && (
        <ul className="inverse-list">
          {params.map((p) => {
            const meta = metaForParam(p);
            const [lowPct, valPct, highPct] = intervalPosition(p, meta.range);
            const relErr = paramRelativeError(p.value, truth?.[p.name]);
            const unit = meta.unit ? ` ${meta.unit}` : "";
            return (
              <li key={p.name} className="inverse-row">
                <div className="inverse-row-top">
                  <strong>{meta.label}</strong>
                  <span className="inverse-val">
                    {p.value.toFixed(meta.digits)}{unit}
                    {" "}
                    <span className="hint">
                      [{p.ci_low.toFixed(meta.digits)}, {p.ci_high.toFixed(meta.digits)}]
                    </span>
                  </span>
                  {relErr != null && (
                    <span className="hint">err {(relErr * 100).toFixed(1)}%</span>
                  )}
                  <span className={p.converged ? "pill pill-normal" : "pill pill-watching"}>
                    {p.converged ? "Converged" : "Not converged"}
                  </span>
                </div>
                <div className="ci-track" aria-hidden="true">
                  <span className="ci-range-min">{meta.range[0]}</span>
                  <div className="ci-bar">
                    <div
                      className="ci-interval"
                      style={{ left: `${lowPct}%`, width: `${Math.max(highPct - lowPct, 1)}%` }}
                    />
                    <div className="ci-point" style={{ left: `${valPct}%` }} />
                  </div>
                  <span className="ci-range-max">{meta.range[1]}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
