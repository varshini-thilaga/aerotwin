# Frontend viewer guide (P3)

How the AeroTwin blade viewer is organised, how to run it, and what data it expects.
The viewer always shows a 2D section field, extruded for visualization. It is not
a full 3D simulation.

## Run it

```bash
python -m geometry.export_fixture     # once, from the repo root: creates the fixture JSON
cd frontend
npm install
npm run dev                           # open http://localhost:5173
npm test                              # unit tests (Vitest)
npm run build                         # TypeScript strict check + production build
```

## Source layout (`frontend/src/`)

| File | Purpose |
| --- | --- |
| `App.tsx` | Loads the data, holds the state (frame, layer, extrude, fixed range) and lays out the page |
| `types.ts` | TypeScript types for the data payload (schema version 1.0) |
| `components/BladeViewer.tsx` | Three.js scene: draws the mesh coloured per vertex, optional extrusion, orbit camera |
| `components/Colormap.ts` | One shared colour scale, colour bar gradient and range helper |
| `components/TimeSlider.tsx` | Time slider with play/pause and speed (0.5x, 1x, 2x, 4x) |
| `components/playback.ts` | Pure playback helpers (next frame, frame interval), covered by unit tests |

## Data the viewer expects

A JSON payload (today a fixture file, later the API) with these fields, all in SI units:

| Field | Meaning |
| --- | --- |
| `nodes` | [nn][x, y] positions in metres |
| `triangles` | [nt][3] node indices |
| `boundary_edges`, `boundary_tags` | boundary edges and the surface each belongs to |
| `times` | [nt] time stamps in seconds |
| `temperature` | [nt][nn] temperature in Kelvin |
| `std` | [nt][nn] uncertainty (standard deviation) in Kelvin |
| `synthetic` | true when the values are fake test data |

The temperature at index `i` always belongs to `nodes[i]`. Node order never changes.

## Controls

- **Layer** switches between temperature and uncertainty.
- **Play / Pause and Speed** animate through the time frames and loop at the end.
- **Time slider** jumps to any frame.
- **Extrude** shows the section as a 12 mm thick solid, for visualization only.
- **Fixed colour range** keeps one colour scale for all frames, so colours stay comparable over time.

## Rules

1. While the data has `synthetic: true`, the page shows a warning that it is fixture data.
2. All layers use the same colormap so colours mean the same thing everywhere.
3. Do not reorder mesh nodes. If the mesh changes, use a new file name and a new fixture.

## Next planned work

- `PointProbe.tsx`: click a point on the blade and plot its temperature over time.
- A typed API client built from the OpenAPI contract, replacing the fixture file.
- Sensor markers, an uncertainty layer view and an anomaly panel.
