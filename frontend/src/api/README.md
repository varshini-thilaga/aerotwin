# API client (P3)

Typed client for the AeroTwin REST contract, schema version 1.0. Files:

| File | Purpose |
| --- | --- |
| `client.ts` | `createClient(baseUrl)` with `createRun`, `getField`, `getAnomalies`, `requestPlacement`; `ApiError`; `decodeField`; schema version check |
| `condition.ts` | Operating-condition vector, limits, validation and the `POST /runs` request builder |
| `config.ts` | Reads `VITE_API_URL`. Empty means fixture mode |

## Use it with a backend

```bash
cd frontend
cp .env.example .env.local        # then set VITE_API_URL=http://localhost:8000
npm run dev
```

The backend must allow CORS from http://localhost:5173. Leave `VITE_API_URL` empty to keep using the fixture files.

## What is covered

| Endpoint | Client method | Status |
| --- | --- | --- |
| `POST /api/v1/runs` | `createRun` | wired to the "Run at this condition" button |
| `GET /api/v1/runs/{id}/field` | `getField` | tested, not yet used by the viewer |
| `GET /api/v1/runs/{id}/anomalies` | `getAnomalies` | tested, not yet used by the anomaly panel |
| `POST /api/v1/runs/{id}/placement` | `requestPlacement` | wired to SensorMarkers with local fallback |
| `GET /api/v1/metrics` | `getMetrics` | wired with fixture fallback |
| `POST /api/v1/runs/{id}/inverse` | `requestInverse` | wired to InversePanel with placeholder fallback |

There is no endpoint in the contract for checking a run's status, so the viewer cannot wait for a run to finish
yet. Ask P4 how a run reports completion.

## Contract checks

The client was written by hand from the examples in the work plan. When `contracts/openapi.yaml` exists:

```bash
npx openapi-typescript ../contracts/openapi.yaml -o src/api/schema.d.ts
```

Then compare the generated types with `client.ts` and fix any difference. Responses with a different major
`schema_version` are rejected with an `ApiError`.
