# AeroTwin viewer: demo script (P3)

A 3 to 4 minute walkthrough of the blade viewer. Everything shown uses **synthetic fixture data**, and the page says so
in an amber line at the top. Say this at the start so nobody mistakes the numbers for model results.

## Before you record

1. From the repo root: `python -m geometry.export_fixture`
2. `cd frontend`, then `npm install` and `npm run dev`
3. Open http://localhost:5173 in a window about 1400 px wide. Use light mode, and set browser zoom so the whole page fits.
4. Start with the time slider at 0, View on "Single field", and the Sensors and Uncertainty hotspots boxes ticked.

## Walkthrough

| Time | Do | Say |
| --- | --- | --- |
| 0:00 | Show the full page | "This is the AeroTwin viewer for a cooled turbine blade section. It is a 2D section field, extruded for visualization. The amber line says the data is synthetic while the solver and models are being finished." |
| 0:20 | Point at the blade, then tick **Extrude** | "The mesh has 509 nodes and 765 triangles, with a cooling-hole layout of four holes. Extrude turns the section into a thick solid for display only." Untick it. |
| 0:40 | Tick **Boundary edges** | "Each boundary carries a tag: pressure side, suction side, leading edge, trailing edge and the four hole walls. The solver uses these tags for boundary conditions." Untick it. |
| 1:00 | Press **Play** in the time slider, try 2x, then pause | "The colour shows temperature in Kelvin. The colour scale is fixed across time so frames stay comparable." |
| 1:20 | Click a point on the blade | "Clicking any point shows its temperature history with the model's uncertainty band, and a dotted line for the current time." |
| 1:40 | Point at the **reliability badge** in the header, then drag the slider to the end | "The badge summarises model uncertainty for the current frame. It gets less reliable as the run goes on, because uncertainty grows." |
| 2:00 | Set **Field layer** to Uncertainty, then back to Temperature. Point at the orange rings and the H chips | "The orange rings mark the three points where the model is least certain. Clicking a chip opens that point's history." |
| 2:20 | Drag the slider slowly past 12 s | "Four sensors sit on the blade. Around 12 seconds S3 starts reading far from the prediction. It first turns amber, 'watching'. After three steps in a row outside the expected range it turns red and the panel explains why." |
| 2:50 | Read the S3 explanation in the Sensor check panel | "The panel gives the size of the deviation, how many sigma it is, when it began, and what to check first. These are rule-based hints, not a diagnosis." |
| 3:10 | Set **View** to "Compare with reference" | "Prediction, reference and absolute error side by side, with MAE, RMSE and max error for the frame." Switch back. |
| 3:30 | Expand **Operating conditions**, move a slider, click **Run at this condition** | "These controls build the request for the backend. The backend is not connected yet, so the page shows the exact request it would send." |
| 3:45 | Expand **Model comparison** | "This table compares the four models. The values are placeholders, and the page warns about that, until the real experiment results arrive." |

## Screenshots to take

Save them in `docs/screenshots/` with these names:

1. `01_overview.png`: the whole page at time 0
2. `02_extruded.png`: Extrude on
3. `03_boundaries.png`: Boundary edges on
4. `04_probe.png`: a point clicked, with the history plot visible
5. `05_uncertainty.png`: Uncertainty layer with hotspot rings
6. `06_anomaly.png`: slider after 13 s, S3 red with its explanation
7. `07_compare.png`: compare view
8. `08_conditions.png`: operating conditions with the request shown

## If something goes wrong

| Problem | Fix |
| --- | --- |
| Page says it could not load the fixture | Run `python -m geometry.export_fixture` from the repo root, then reload |
| No compare option | The fixture is old. Regenerate it with the command above |
| Sensor check shows nothing | Same cause: regenerate the fixture |
| Blank 3D area | Check that the browser has WebGL enabled |

## Limits to state if asked

- All field values, sensor readings and the model comparison table are synthetic or placeholders.
- Sensor positions, anomaly thresholds (2 sigma, 10 K, 3 steps) and the condition ranges are placeholders.
- The viewer reads fixture files. The API client is written and tested, but the viewer is not switched to live data yet.
