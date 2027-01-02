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
| Blade heatmap, auto-fit camera, extrusion depth shading, reliability mask, anomaly halos, recommended diamonds | `components/BladeViewer.tsx`, `components/Colormap.ts` |
| Binary float32 frame buffer preloading for scrubbing | `frameBuffer.ts` |
| Time slider with play, pause, speed and keyboard shortcuts | `components/TimeSlider.tsx`, `components/playback.ts`, `keyboard.ts` |
| Click a point to see predicted T(t), uncertainty band and reference curve | `components/PointProbe.tsx`, `components/pick.ts` |
| Layer panel: temperature, uncertainty, error vs reference, mask low reliability, overlays | `components/LayerPanel.tsx` |
| Existing and recommended sensor markers with placement request (API or local placeholder) | `sensors.ts`, `placement.ts`, `components/SensorMarkers.tsx` |
| Sensor check with persistence rule and explanations | `anomalies.ts`, `components/AnomalyPanel.tsx` |
| Reliability badge and uncertainty hotspots | `reliability.ts`, `components/ReliabilityBadge.tsx` |
| Compare view: prediction, reference, error, MAE, RMSE, max error, relative L2 | `components/CompareView.tsx`, `metrics.ts` |
| Inverse parameter estimation (k, h) with confidence-interval bars | `inverse.ts`, `components/InversePanel.tsx` |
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

102 unit tests cover the colormap, playback, node picking, frame buffer, sensors, placement, inverse parameter helpers, anomalies, reliability (including per-node masking), error metrics (including relative L2), keyboard shortcuts, the condition builder, the metrics table and the API client (with a fake `fetch`). The 3D rendering itself is checked by eye with `npm run dev`.
