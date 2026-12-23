import {
  CONDITION_LIMITS, DEFAULT_CONDITION, sameCondition, validateCondition, type OperatingCondition,
} from "../api/condition";

interface Props {
  condition: OperatingCondition;          // value being edited
  current: OperatingCondition;            // condition of the run on screen
  onChange: (c: OperatingCondition) => void;
  onApply: () => void;
}

const FIELDS: { key: keyof OperatingCondition; label: string; unit: string; digits: number }[] = [
  { key: "t_gas_peak_K", label: "Peak gas temperature", unit: "K", digits: 0 },
  { key: "h_scale", label: "Heat-transfer scale h", unit: "×", digits: 2 },
  { key: "ramp_s", label: "Ramp time", unit: "s", digits: 0 },
];

export default function ConditionPanel({ condition, current, onChange, onApply }: Props) {
  const invalid = validateCondition(condition);
  const changed = !sameCondition(condition, current);
  return (
    <section className="condition" aria-label="Operating conditions">
      <div className="cond-grid">
        {FIELDS.map((f) => {
          const lim = CONDITION_LIMITS[f.key];
          return (
            <label key={f.key} className="cond-field">
              <span>
                {f.label}: <strong>{condition[f.key].toFixed(f.digits)} {f.unit}</strong>
              </span>
              <input
                type="range"
                min={lim.min}
                max={lim.max}
                step={lim.step}
                value={condition[f.key]}
                onChange={(e) => onChange({ ...condition, [f.key]: Number(e.target.value) })}
                aria-invalid={invalid.includes(f.key)}
              />
              <span className="cond-range">{lim.min} to {lim.max} {f.unit}</span>
            </label>
          );
        })}
      </div>
      <div className="cond-actions">
        <button type="button" onClick={onApply} disabled={!changed || invalid.length > 0}>
          Run at this condition
        </button>
        <button type="button" onClick={() => onChange(current)} disabled={!changed}>Reset to current</button>
        <button type="button" onClick={() => onChange(DEFAULT_CONDITION)}>Nominal</button>
        <span className="hint">
          On screen: {current.t_gas_peak_K} K, h × {current.h_scale}, ramp {current.ramp_s} s. Placeholder ranges.
        </span>
      </div>
    </section>
  );
}
