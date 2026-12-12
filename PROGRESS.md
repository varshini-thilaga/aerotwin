# AeroTwin Phase 1 — Progress Log

- **Branch:** `varshini-C-R`
- **Owner:** Person 1 (Scientific Core)
- **Last Updated:** 2026-12-12

---

## Completed Milestones

### M0: Inspection, specification, plan (`COMPLETE` — awaiting user approval to start M1)
- **Repository inspection:**
  - Verified branch `varshini-C-R` at initial commit `e470247` (`origin/varshini-C-R`, matching `origin/main`).
  - Preserved existing uncommitted user workspace files: modified `README.md`, untracked `docs/project_overview.md`, and empty placeholder files (`docs/development_roadmap.md`, `docs/mathematical_model.md`, `docs/system_architecture.md`).
- **Files created/updated in M0:**
  - [`.gitignore`](.gitignore): ignores `.venv/`, Python caches, model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), large binary arrays (`*.npy`, `*.npz`, `*.h5`), `datasets/*` (keeping `datasets/README.md`, `manifest.json`, and `datasets/samples/`), `.pytest_cache/`, `.ruff_cache/`.
  - [`docs/scientific_spec.md`](docs/scientific_spec.md): complete dimensional & scaled governing equations, outward-normal BC sign conventions, illustrative default turbine-section case ($L_x=0.02\text{ m}$, $L_y=0.01\text{ m}$, $t \in [0, 20\text{ s}]$, $k=20$, $\rho=8200$, $c_p=500$, $h_{\text{top}}=1000$, $h_{\text{bot}}=500$), compatibility & hard-case definitions, full nondimensionalization chain-rule derivation with fixed $\alpha_{\text{ref}}$, Section 7 doc roadmap, and explicit limits.
  - [`docs/plan.md`](docs/plan.md): folder layout plan, engineering standards, M0–M12 gate table, assumptions, and questions for M0 approval.
  - [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml): pinned dependencies (`torch==2.15.0`, `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pyyaml==6.0.4`, `pytest==9.2.0`, `ruff==0.17.7`), `pytest` (`slow` marker), and `ruff` configuration.
  - [`datasets/README.md`](datasets/README.md): documents git-ignore policy for generated datasets vs manifests/samples.
  - [`backend/tests/test_environment.py`](backend/tests/test_environment.py): Python 3.11+ and core scientific library import smoke tests.
- **Measured environment & test results (M0):**
  - Virtual environment `.venv` created via `uv` with Python `3.12.16`.
  - Installed versions: `torch==2.15.0+cpu` (`cuda: False`), `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pyyaml==6.0.4`, `pytest==9.2.0`, `ruff==0.17.7`.
  - `pytest -v`: `2 passed in 4.10s`.
  - `ruff check .` and `ruff format --check .`: passed cleanly.
- **Experiments status:** All solver and ML benchmarks are `PENDING` (scheduled in M2–M11).

---

## Open Issues & Decisions Needed

1. **M0 Approval Gate:** Waiting for user review of assumptions and questions in [`docs/plan.md`](docs/plan.md) (default ramp parameters, pure PyTorch without DeepXDE, handling of pre-existing 0-byte `docs/*.md` files, and approval to start M1).
2. **Compute device note:** Host has an NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM), while standard PyPI `torch==2.15.0` installed on Windows is CPU-only (`2.15.0+cpu`). CPU execution works now; if GPU speedups are needed for M6–M10 ensembles, CUDA wheels can be installed in `.venv` without changing `requirements.txt` compatibility.

---

## Next Step

After user approval of M0:
- **M1: Interface contract** — implement typed dataclasses, protocols, export format schema, and clearly labeled dummy engine in `backend/inference/` with unit tests and `docs/interfaces.md` (no FastAPI dependency).
