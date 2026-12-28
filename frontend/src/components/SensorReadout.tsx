import type { SnappedSensor } from "../sensors";

interface Props {
  sensors: SnappedSensor[];
  values: number[];           // field values for the current frame, one per node
  unit: string;
  selected: number | null;    // probed node, to highlight a matching sensor
  onSelect: (node: number) => void;
}

/** Current value at each sensor. Clicking a chip opens its time history in the point probe. */
export default function SensorReadout({ sensors, values, unit, selected, onSelect }: Props) {
  return (
    <section className="sensors" aria-label="Sensor readings">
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
    </section>
  );
}
