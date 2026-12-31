# frontend/ (owner: P3)

React 19 + TypeScript (strict) + Three.js viewer for the AeroTwin blade section, with Plotly for time histories.
The viewer always shows a 2D section field, extruded for visualization.

## Run it

```bash
python -m geometry.export_fixture   # once, from the repo root: writes the fixture JSON
cd frontend
npm install
npm run dev                         # http://localhost:5173
npm test                            # Vitest unit tests
npm run build                       # TypeScript strict check and production build
```

Set `VITE_API_URL` in `.env.local` to call a backend. Leave it empty to use the fixture. See `src/api/README.md`.

## Features

| Feature | Where |
| --- | --- |
| Blade heatmap, shared colour scale, extrusion, boundary edges | `components/BladeViewer.tsx`, `components/Colormap.ts` |
| Time slider with play, pause and speed | `components/TimeSlider.tsx`, `components/playback.ts` |
| Click a point to see its temperature history with an uncertainty band | `components/PointProbe.tsx`, `components/pick.ts` |
| Layer panel: field layer, view mode, overlays | `components/LayerPanel.tsx` |
| Sensor markers and readout chips | `sensors.ts`, `components/SensorReadout.tsx` |
| Sensor check with persistence rule and explanations | `anomalies.ts`, `components/AnomalyPanel.tsx` |
| Reliability badge and uncertainty hotspots | `reliability.ts`, `components/ReliabilityBadge.tsx` |
| Compare view: prediction, reference, error, MAE, RMSE | `components/CompareView.tsx`, `metrics.ts` |
| Operating conditions and run request | `components/ConditionPanel.tsx`, `api/condition.ts` |
| Model comparison table | `components/MetricsPanel.tsx`, `metricsTable.ts` |
| Typed API client | `api/client.ts`, `api/config.ts` |

## Data

The fixture file `public/fixtures/blade_fixture.json` is written by `geometry/export_fixture.py` from
`data/mesh/blade_v2.npz` (pass `--mesh` to use another mesh). It contains the mesh, a synthetic temperature and uncertainty field, a synthetic
reference field, a placeholder sensor layout with synthetic readings (one injected fault), and the nominal
operating condition. `public/fixtures/metrics_fixture.json` holds placeholder model-comparison values.
Both are marked as synthetic or placeholder on screen.

## Placeholders to replace

| What | Where | Needed from |
| --- | --- | --- |
| Real field data | fixture, then API | P1 and P4 |
| Sensor layout | `geometry/export_fixture.py`, `sensors.ts` | team |
| Anomaly thresholds (2 sigma, 10 K, 3 steps) | `anomalies.ts` | P2 |
| Reliability thresholds | `reliability.ts` | P2 |
| Condition ranges | `api/condition.ts` | P1 |
| Model comparison results | `metrics_fixture.json` | P1 |

## Tests

73 unit tests cover the colormap, playback, node picking, sensors, anomalies, reliability, error metrics, the
condition builder, the metrics table and the API client (with a fake `fetch`). The 3D rendering itself is checked by
eye with `npm run dev`.
