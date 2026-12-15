# frontend/ (owner: P3)

React + TypeScript (strict) + Three.js viewer.

```bash
cd frontend
npm install
python -m geometry.export_fixture   # run once from repo root to create the fixture
npm run dev                         # http://localhost:5173
npm test && npm run build
```
Uses a synthetic fixture until P4's mock server and real API are ready.
