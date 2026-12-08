# Dynamic Geospatial Object Search

Semantic text search over New York State's 2022 NAIP aerial imagery. Sources
are native 0.6 m/pixel RGB GeoTIFFs. GeoRSCLIP encodes 256 x 256 pixel chips
(153.6 x 153.6 meters), using a 192-pixel stride for **25% overlap**.

## Fall 2026 project results

The desktop app searches **12.2 million chips** across the 2022 base collection
and the separate 2021-release gap-fill supplement. You can inspect native
imagery on the map, revisit saved searches, and bookmark chips. Optional
LLMDet detection draws object boxes on retrieved chips. See the
[semester poster](docs/dynamic-geospatial-object-search-poster.pdf) for
example searches.

On the 11.99-million-vector base collection, median retrieval was **6.28 s**
for Balanced indexed search across 12 phrases and **101.61 s** for three
independently timed exact scans. Balanced recovered an average of **99.75%**
of exact top-100 chips. These figures measure vector retrieval.
[Benchmark methodology](docs/nys-search-index.md#statewide-measurements) ·
[Detector evaluation](docs/nys-object-detection.md#measurement-and-limitations)

Try the [synthetic desktop workflow](docs/DEVELOPMENT.md#synthetic-ui-and-fixtures)
with generated imagery and mock search results. It runs without the statewide
dataset, model checkpoints, or a GPU.

## Develop without project data

For a new development task, start with the [current project state](docs/PROJECT_STATE.md)
and the repository's [agent guide](AGENTS.md). Frontend-specific instructions
are in [frontend/AGENTS.md](frontend/AGENTS.md).

For code changes without the statewide dataset or a GPU, use the
[isolated development workflow](docs/DEVELOPMENT.md):

```powershell
.\scripts\setup-dev.ps1
Push-Location frontend
try { npm.cmd ci --ignore-scripts --no-audit --no-fund } finally { Pop-Location }
.\scripts\validate.ps1 -Mode Offline
.\frontend\scripts\dev-synthetic.ps1
```

This creates an independent CPU test environment and synthetic UI fixtures.
See [architecture](docs/ARCHITECTURE.md), [contracts](docs/CONTRACTS.md), and the
read-only `scripts/doctor.ps1` command for navigation and prerequisites.

## Run

Use Python 3.12. Install the appropriate GPU PyTorch build first; this machine
uses an AMD RX 9070 XT with ROCm. See the
[GPU setup guide](docs/rx-9070xt-embedding-setup.md).

```powershell
.\scripts\setup-nys.ps1 -Embeddings
.\scripts\embed-nys.ps1 -Plan
.\scripts\embed-nys.ps1 -SmokeTest -Offline
# Full statewide run, after checking the smoke test:
.\scripts\embed-nys.ps1 -Offline
# Reattach to background progress:
.\scripts\embed-nys.ps1 -Monitor
# Safely pause and test whichever embeddings are saved:
.\scripts\embed-nys.ps1 -Pause
.\scripts\search-nys.ps1 -Query 'baseball field' -Offline
.\scripts\embed-nys.ps1 -Unpause -Offline
# Once the collection is complete or safely paused, build the CPU search index:
.\scripts\build-search-index.ps1
.\scripts\search-nys.ps1 -Query 'fighter jet' -Offline -SearchEffort Thorough
# Interactive map, chip previews, and indexed search:
.\frontend\scripts\launch.ps1
```

The download on this machine is complete. On a new computer, install downloader
dependencies with `scripts\setup-nys.ps1`, then run
`scripts\download-nys-naip.ps1`. See the
[download guide](docs/nys-naip-download.md) and the
[tiling, embedding, and search guide](docs/nys-pipeline.md) for progress,
pause/resume, directory structure, storage, and verification.
The embedding launcher starts a background worker or attaches to the existing
one. Closing the progress monitor leaves embedding running; use `-Pause` to
save the current source tile and release the GPU before searching.

The two audited interior gaps have an additive, separately labeled NAIP
gap-fill pipeline. See the [gap-fill guide](docs/nys-gapfill.md) for download,
verification, embedding, combined search, and strict base-only operation.

## Layout

```text
configs/nys-georsclip.json       # Shared grid and pinned model settings
scripts/                        # Setup, download, embed, search launchers
src/geospatial_search/          # Native-window readers, GPU model, atomic bundles
tests/                          # Synthetic regression tests; no real imagery
docs/                           # NYS operating guides
data/nys-naip-2022-rgb-060m/      # Ignored imagery, provenance, embeddings, results
temp/                           # Ignored temporary AI scripts/plans
```

Chips are read directly from TIFF windows rather than saved as millions of
individual image files. Each source TIFF gets one compatible bundle containing
`embeddings.f16.npy`, `chips.geoparquet`, and `run.json`. Vectors are normalized
in float32 and stored as float16. Search uses a compatible CPU IVF-PQ index to
find candidates, then scores those candidates from the original vectors. Exact
full-scan search remains available. See the [search index guide](docs/nys-search-index.md)
for measured speed, recall, and controls for requesting more matches.
The desktop can also run [LLMDet object detection](docs/nys-object-detection.md)
on retrieved chips and fetch more neighbors while recent tiles yield detections.
All geographic footprints use WGS84, while pixel windows
retain their original raster CRS and transform.

Imagery, checkpoints, embeddings, local environments, and generated previews
stay out of Git. Code is [MIT licensed](LICENSE); imagery and model licenses
apply separately. Cite GeoRSCLIP using [CITATION.cff](CITATION.cff).
