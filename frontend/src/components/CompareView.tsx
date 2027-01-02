import { useMemo } from "react";
import BladeViewer from "./BladeViewer";
import { rangeOf } from "./Colormap";
import { errorField, errorMetrics } from "../metrics";
import type { BladeData } from "../types";

interface Props {
  data: BladeData & { reference: number[][] };
  frame: number;
  extruded: boolean;
}

/** Prediction, reference and absolute error side by side. Prediction and reference share one colour range. */
export default function CompareView({ data, frame, extruded }: Props) {
  const pred = data.temperature[frame]!;
  const ref = data.reference[frame]!;
  const err = useMemo(() => errorField(pred, ref), [pred, ref]);
  const metrics = useMemo(() => errorMetrics(pred, ref), [pred, ref]);

  const fieldRange = useMemo(() => rangeOf([...data.temperature, ...data.reference]), [data]);
  const errRange = useMemo<[number, number]>(() => {
    let max = 0;
    data.temperature.forEach((p, f) => {
      for (let i = 0; i < p.length; i++) max = Math.max(max, Math.abs(p[i]! - data.reference[f]![i]!));
    });
    return [0, Math.max(max, 1)];
  }, [data]);

  return (
    <section className="compare" aria-label="Prediction, reference and error">
      <div className="cmp-grid">
        <figure className="cmp">
          <figcaption>Prediction (K)</figcaption>
          <BladeViewer mesh={data} values={pred} range={fieldRange} extruded={extruded} />
        </figure>
        <figure className="cmp">
          <figcaption>Reference (K)</figcaption>
          <BladeViewer mesh={data} values={ref} range={fieldRange} extruded={extruded} />
        </figure>
        <figure className="cmp">
          <figcaption>Absolute error (K), scale 0 to {errRange[1].toFixed(0)}</figcaption>
          <BladeViewer mesh={data} values={err} range={errRange} extruded={extruded} />
        </figure>
      </div>
      <p className="metrics">
        This frame: MAE {metrics.mae.toFixed(2)} K · RMSE {metrics.rmse.toFixed(2)} K · max error {metrics.max.toFixed(2)} K · rel. L2 {(metrics.relL2 * 100).toFixed(2)}%
      </p>
    </section>
  );
}
