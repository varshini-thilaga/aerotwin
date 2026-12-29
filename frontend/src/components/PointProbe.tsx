import { useEffect, useRef } from "react";
import Plotly from "plotly.js-basic-dist-min";

interface Props {
  times: number[];            // seconds
  temperature: number[];      // K at the probed node, one per frame
  std: number[];              // K, same length
  reference?: number[];       // K, optional reference (ground truth) at the probed node
  node: number;
  x: number;                  // metres
  y: number;                  // metres
  currentTime: number;        // seconds, drawn as a vertical line
}

function cssVar(name: string, fallback: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export default function PointProbe({ times, temperature, std, reference, node, x, y, currentTime }: Props) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const ink = cssVar("--ink", "#1b2430");
    const muted = cssVar("--muted", "#5b6676");
    const line = cssVar("--line", "#d5d9e0");
    const upper = temperature.map((t, i) => t + std[i]!);
    const lower = temperature.map((t, i) => t - std[i]!);
    const data: Record<string, unknown>[] = [
      { x: times, y: upper, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      {
        x: times, y: lower, mode: "lines", line: { width: 0 }, fill: "tonexty",
        fillcolor: "rgba(43,123,214,0.18)", hoverinfo: "skip", name: "± std",
      },
      { x: times, y: temperature, mode: "lines", line: { color: "#2b7bd6", width: 2 }, name: "Prediction" },
    ];
    if (reference && reference.length === times.length) {
      data.push({
        x: times, y: reference, mode: "lines",
        line: { color: ink, width: 1.5, dash: "dash" },
        name: "Reference",
      });
    }
    const layout = {
      margin: { l: 56, r: 12, t: 8, b: 40 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: ink, size: 12 },
      xaxis: { title: { text: "Time (s)" }, gridcolor: line, zerolinecolor: line, color: muted },
      yaxis: { title: { text: "Temperature (K)" }, gridcolor: line, zerolinecolor: line, color: muted },
      legend: { orientation: "h", y: 1.18 },
      shapes: [{
        type: "line", x0: currentTime, x1: currentTime, yref: "paper", y0: 0, y1: 1,
        line: { color: muted, width: 1, dash: "dot" },
      }],
    };
    void Plotly.react(el, data, layout, { displayModeBar: false, responsive: true });
  }, [times, temperature, std, reference, currentTime]);

  useEffect(() => {
    const el = host.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return (
    <section className="probe" aria-label="Point probe">
      <p className="probe-title">
        Node {node} at x = {(x * 1000).toFixed(1)} mm, y = {(y * 1000).toFixed(1)} mm
      </p>
      <div ref={host} className="probe-plot" />
    </section>
  );
}
