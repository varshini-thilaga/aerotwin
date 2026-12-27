import type { Reliability } from "../reliability";

const TEXT: Record<Reliability, string> = {
  high: "High reliability",
  medium: "Medium reliability",
  low: "Low reliability",
};

interface Props {
  level: Reliability;
  maxStd: number;     // Kelvin, shown so the badge is explainable
}

export default function ReliabilityBadge({ level, maxStd }: Props) {
  return (
    <span role="status" className={`badge badge-${level}`} title="Based on the largest model uncertainty (std) in the current frame">
      {TEXT[level]}
      <span className="badge-detail">max ± {maxStd.toFixed(0)} K</span>
    </span>
  );
}
