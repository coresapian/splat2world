# splat2world agent guide

## Project overview for agents

splat2world is a Python pipeline that converts iPhone video or an image folder into a trained Gaussian splat, a TSDF mesh, and GLB exports, with validation. The package is defined in `pyproject.toml` (name `splat2world`, version `0.1.1`, `requires-python >=3.10`, core dependency `numpy>=1.26`). Console entry points are `splat2world` (`orchestrator:main`), `splat2world-validate` (`validate:main`), and `splat2world-4k4world` (`fourk4world_adapter:main`). The `world-explorer/` subproject is a TypeScript and Vite web viewer (see `world-explorer/package.json`).

## Build, test, and verification commands

```bash
python -m unittest discover -s tests
```

```bash
pip install -e .
```

Optional dependency groups are declared in `pyproject.toml`: `api` (FastAPI and uvicorn), `mesh` (scipy, gsplat, Open3D, pycolmap, torch, plyfile, opencv-python, splat-packages), and `test` (pytest and httpx). For the web viewer, the verified scripts in `world-explorer/package.json` are `npm run dev`, `npm run build`, and `npm test`. No Makefile is configured. No continuous integration workflow is configured. No linter is configured.

## Repository structure

- `orchestrator.py`: primary pipeline entry point.
- `validate.py`: validation entry point.
- `tsdf_mesh.py`, `shared_parsers.py`: mesh and parsing modules.
- `mvtracker_adapter.py`, `mvtracker_capture.py`: MVTracker integration.
- `fourk4world_adapter.py`: feed-forward front end.
- `api.py`: FastAPI surface.
- `tests/`: Python test suite.
- `world-explorer/`: TypeScript and Vite web viewer.
- `benchmarks/`, `proof/`, `prop-prototype/`, `mapsplat-test/`, `blender-verification/`, `wildtrack3d-live/`, `paper/`: supporting experiments, records, and assets.
- `pyproject.toml`, `requirements.txt`: package and environment definitions.

## Code style and conventions

Python modules are distributed as top-level `py-modules` listed in `pyproject.toml`. Commands, versions, and dependency floors MUST be taken from `pyproject.toml`, `requirements.txt`, `SETUP.md`, and `world-explorer/package.json`, not inferred. Documentation MUST follow American English and the style rules in `docs/DOCUMENTATION_RULES.md`.

## Boundaries and prohibitions

- Agents MUST comply with [the documentation rules](./docs/DOCUMENTATION_RULES.md).
- Agents MUST NOT commit secrets, credentials, or populated environment files; `.env` is excluded by `.gitignore`.
- Agents MUST NOT commit pipeline data or model artifacts excluded by `.gitignore`, including `*.ply`, `*.splat`, `*.spz`, `*.sog`, `*.glb`, and checkpoint files.
- Agents MUST NOT disable tests or bypass verification to complete a change.

## Authoritative documentation references

- [Documentation rules](./docs/DOCUMENTATION_RULES.md)
- [Repository readme](./README.md)
- [Repository changelog](./CHANGELOG.md)
- [Setup guide](./SETUP.md)
- [Usage guide](./USAGE.md)
- [Validation guide](./VALIDATION.md)
- [Engineering plan](./ENGINEERING_PLAN.md)
