# Current project state

Semester handoff verified **2026-12-08** on the existing Windows checkout.
Use live configuration, manifests, collection catalogs, and OS locks to confirm
the state of a running job. See [../AGENTS.md](../AGENTS.md) for operating
constraints and update this handoff after material changes.

## Fall 2026 handoff

The [semester poster](dynamic-geospatial-object-search-poster.pdf) shows the
desktop workflow, indexed retrieval results, and LLMDet examples. To try the UI
with generated imagery and mock searches, follow the
[synthetic demo setup](DEVELOPMENT.md#synthetic-ui-and-fixtures) and run
`.\frontend\scripts\dev-synthetic.ps1` from the repository root. On the
configured NYS checkout, use `.\frontend\scripts\launch.ps1` for real imagery.

The desktop now keeps bookmark navigation tied to the active result list.
Search status and result reads retry after a brief interruption. After the
automatic retries are exhausted, **Retry search status** checks the original
task. The live imagery check intercepts search, model, history cleanup, and
overview preparation requests from page startup. The
[offline busy-worker test](../frontend/tests/test_model_residency.py) covers
rejection of queries while the backend is busy.

### Verification

Local validation of code revision `e2737a24c14cf5aae16913feedc3086c7069e351`
passed on December 8. Offline mode ran 113 backend and 64 frontend service
tests with zero skips, plus Ruff, TypeScript, and the UI build. Docs mode passed.
The synthetic Edge check verified bookmark navigation and recovery from injected
progress and result read failures. The live imagery check loaded real tiles
and previews, exercised simulated workflows, and verified four viewport sizes.
GitHub Actions passed the Windows offline, Docs, and synthetic Edge checks on
the same revision. [GitHub Actions run](https://github.com/tylerlammey/Dynamic-Geospatial-Object-Search/actions/runs/48187485950)

The November runs below remain the reference for GPU and detector measurements.

`scripts/doctor.ps1` observed complete base and supplement catalogs and idle
ownership locks on the local checkout. The counts below come from those
catalogs.

### Next evaluation

The main research question for the next semester is how well retrieval finds
relevant locations and how well detector boxes match labeled objects on held-out
aerial imagery. Follow the
[ground-truth benchmark proposal](../PROJECT_IMPROVEMENTS.md#ground-truth-retrieval-benchmarks-2026-10-14)
to measure ranked retrieval and detector precision and recall using independent
labels. The [index measurements](nys-search-index.md#statewide-measurements)
quantify agreement with exact vector ranking, and the
[detector guide](nys-object-detection.md#measurement-and-limitations) describes
the exploratory tile review.

## What exists

Local semantic search over NYS aerial imagery, with an Electron desktop map,
native-chip inspector, saved searches, bookmarks, and GPU model preload.
Optional LLMDet detection checks retrieved native chips and shows object boxes
on the map. The standalone model-selection benchmarks and isolated developer
workflow are on `main`.

| Collection | Source TIFFs | Published vectors | Local state |
| --- | ---: | ---: | --- |
| Frozen NYS 2022 NAIP base | 3,805 | 11,985,388 | Complete |
| Separate 2021-release gap supplement | 75 | 229,533 | Complete |
| Combined search | 3,880 | 12,214,921 | Available |

The supplement fills two audited interior land gaps. Its eastern acquisitions
are September/November 2021; western acquisitions are April 29, 2022. Release
year and acquisition date are distinct. This does not establish complete
coverage of every coastal/open-water omission. Valid base pixels take display
precedence; Settings and CLI support strict base-only imagery/search.

## Architecture and model

- `src/geospatial_search/`: acquisition, lazy native TIFF windows, pinned model,
  atomic per-source NumPy/GeoParquet/run bundles, pause/resume, and retrieval.
- Base retrieval uses CPU Faiss IVF-PQ with original-vector rescoring. The small
  supplement uses bounded exact search; compatible scores merge across datasets.
  Qualified seen IDs support requests for additional matches. See
  [nys-search-index.md](nys-search-index.md).
- `frontend/ui/` is TypeScript/Leaflet; `frontend/desktop/` is Electron;
  `frontend/service/` is an authenticated loopback Python service using existing
  backend helpers. It builds display overviews/cache and reads source imagery.
- UI transport/types and tile scheduling now have separate modules. Service
  HTTP/security routing is in `http_server.py`; `server.py` retains application
  orchestration and re-exports the transport classes. Exact retrieval receives
  progress callbacks rather than replacing the backend module's global tqdm.
- Isolated development uses `.venv-dev` with pinned CPU test dependencies,
  marked synthetic TIFF/vector fixtures, and a separate mock query/model service.
  The four fingerprinted core source files and production configs are unchanged.
  See [development](DEVELOPMENT.md), [architecture](ARCHITECTURE.md), and
  [contracts](CONTRACTS.md). Windows CI covers offline and synthetic browser tiers.
- Map zoom retains and scales loaded tiles until replacements fade in. Model
  preload reuses one GPU process; history cleanup covers frontend and backend
  saved searches while preserving source data and embeddings.

Both configs pin `BiliSakura/GeoRSCLIP-ViT-H-14` to
`09af41b95fbb7b4bf884904e0d3c2777e83740bc`, using OpenCLIP `ViT-H-14` and
`laion2b_s32b_b79k` preprocessing. Native RGB is 0.6 m/pixel. Chips are 256 x 256
pixels (153.6 m square), stride 192 (25% overlap), at least 95% valid. Vectors
have 1,024 dimensions, are normalized in float32, and stored as float16.
Geographic metadata uses EPSG:4326, longitude first; source grids stay NAD83 UTM.

## Locations and environment

All paths below are relative to the repository root. Let **JOB** mean
`data/nys-naip-2022-rgb-060m/` and **SUPPLEMENT** mean
`JOB/supplements/naip-2021-release-gapfill/`.

| Artifact | Location |
| --- | --- |
| Immutable base TIFFs | `JOB/imagery/utm17`, `utm18`, `utm19` |
| Base manifest/provenance | `JOB/manifest.json`, `records/`, `metadata/` |
| Base bundles and index | `JOB/embeddings/georsclip-vith14-s256-st192/` (`shards/`, `search-index/`) |
| Supplement TIFFs/provenance | `SUPPLEMENT/imagery/utm18/`, `manifest.json`, `records/`, `metadata/` |
| Supplement bundles | `SUPPLEMENT/embeddings/georsclip-vith14-s256-st192/` |
| CLI search results | `JOB/search-results/` |
| Frontend saved searches/query vectors | `frontend/state/searches/`, `frontend/state/text-vectors/` |
| Frontend display cache/logs | `frontend/cache/`, `frontend/logs/` |
| Ignored working notes | `temp/`; frontend-specific notes may use `frontend/temp/` |

Use the existing `.venv` (Python 3.12) and Node dependencies in
`frontend/node_modules/`. The machine uses an AMD RX 9070 XT with ROCm-enabled
PyTorch exposed through `torch.cuda`; no silent CPU fallback. See
[rx-9070xt-embedding-setup.md](rx-9070xt-embedding-setup.md).
The job's shared cap is 300 decimal GB with a 5 GB reserve. Frontend display
cache has separate bounded accounting, currently 5 GB in `frontend/settings.json`.
Weights may use the existing external Hugging Face cache.
Use `.venv-dev` for synthetic checks, never install its CPU dependency snapshot
into `.venv`. Runtime observations do not authorize changes to an active owner.

## Working commands

Run from the repository root; GPU queries require idle embedding workers and
available shared locks. Unload a resident frontend model before CLI queries or
embedding. Download and embedding are already complete on this machine.

```powershell
.\frontend\scripts\launch.ps1
# Isolated CPU checks and synthetic UI; no production data/GPU required.
.\scripts\validate.ps1 -Mode Offline
.\scripts\validate.ps1 -Mode Docs
.\scripts\validate.ps1 -Mode SyntheticBrowser
.\frontend\scripts\dev-synthetic.ps1
# Small read-only metadata/lock observations; no model loading by default.
.\scripts\doctor.ps1
.\scripts\search-nys.ps1 -Query 'baseball field' -TopK 10 -Offline
.\scripts\search-nys.ps1 -Query 'baseball field' -BaseOnly -Offline
# Read-only progress snapshots; these do not start embedding.
.\scripts\embed-nys.ps1 -Status
.\scripts\embed-nys-gapfill.ps1 -Status

$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
$env:PYTHONPATH = 'src;frontend/service'
.\.venv\Scripts\python.exe -B -m unittest discover -s frontend/tests -v
.\frontend\scripts\build.ps1
node .\frontend\tests\verify-zoom.mjs
```

Pause/resume, acquisition, and smoke-test procedures are in
[nys-pipeline.md](nys-pipeline.md), [nys-naip-download.md](nys-naip-download.md),
and [nys-gapfill.md](nys-gapfill.md). Frontend test/packaging procedures are in
[../frontend/AGENTS.md](../frontend/AGENTS.md). Last relevant verification:
2026-10-14 isolated validation passed 82 backend and 58 frontend service tests
with no skips, scoped Ruff lint/format, TypeScript/Vite, dependency consistency,
and local documentation checks. Synthetic headless Edge smoke passed and its
screenshot was inspected. The earlier Windows package was not rebuilt for these
developer changes; rebuild packaging explicitly before using an updated package.
Real-imagery UI and delayed single-step/rapid zoom checks also passed, with
screenshots inspected, no browser runtime errors, and no real GPU inference.
PowerShell scripts parsed successfully. The explicit GPU smoke mode was added
but not run; no full embedding job was launched.

The first GitHub Windows run passed dependency setup, synthetic suites, build,
and docs but exposed duplicate Node PATH matches in the browser launcher.
Developer command resolution now selects one executable in PATH precedence
order; the regression covers both validation and diagnostics under Windows
PowerShell and PowerShell 7 when installed.

The 2026-10-14 [test audit](TEST_AUDIT.md) reviewed all 140 Python methods,
three browser programs, and CI/tooling. It identified missing boundary coverage
and several assertions that needed stronger evidence. The December live UI
check removed the conditional search probe identified in the audit. The audit
records the remaining recommendations.

## Known limitations and discussed next steps

- 2026-10-26: standalone model research/benchmarks live in
  [../benchmarks/model_selection/README.md](../benchmarks/model_selection/README.md).
  They reference existing embedded native windows and isolate new dependencies,
  checkpoints, scripts and results. At the time of measurement these stages
  were not application functionality. The small assistant-created annotation
  audit is exploratory and not human-verified
  accuracy/calibration evidence; see its report for measured compatibility and
  limitations. No production recipe, retrieval defaults or environment changed.

- 2026-11-14: Desktop search adds [LLMDet Large detection](nys-object-detection.md)
  and detector-driven candidate requests. The worker checks the original embedded
  RGB windows, publishes native boxes and map polygons, and uses recent detection
  yield to fill the requested chip count within a configured budget. Similarity-only
  search remains selectable. On the RX 9070 XT, a stricter airplane query
  checked four real tiles in two retrieval rounds to return two detected chips.
  A second query reused the resident detector and confirmed the default cutoff.
  Both models held the existing locks; peak allocated/reserved memory was
  8.32/8.58 GiB in that smoke. Offline validation passed 101 backend and 64
  frontend tests, plus lint, formatting, and the UI build. The synthetic Edge
  smoke exercised a refill, chip and map boxes, and the similarity-only toggle.
  Decision-model gating is still standalone research.

- 2026-11-14 follow-up: Detection now returns a variable number of qualifying
  tiles and continues while recent candidates yield matches, bounded by a
  256-tile default limit. The box cutoff is 0.30 with within-tile overlap
  suppression. The RX 9070 XT ran 864 tile/query pairs across nine ranked
  searches. In the 104 reviewed pairs (four ambiguous left out), the new
  defaults retained 68/69 positives and accepted 23/35 negatives, compared
  with 69/69 and 35/35 before. The [detection guide](nys-object-detection.md)
  records the score sweep and remaining semantic confusions. The 110 backend
  and 64 frontend tests, UI build, docs and synthetic Edge smoke passed.

- 2026-11-14 follow-up: Detection results rank by strongest box confidence
  with similarity as the tie breaker. The map hides tile outlines and large
  partial boxes by default, and containment suppression removes nested
  duplicates. Verified the exact saved race-track tile with the RX 9070 XT
  and the actual UI with saved results and live map imagery. Offline validation
  passed 113 backend and 64 frontend tests; the synthetic browser flow passed.

- Data paths are checkout-relative, not yet a configurable external job root.
  A fresh clone/worktree lacks local imagery, vectors, weights, environments,
  and generated assets. Do not move the existing dataset or assume a new
  worktree shares it. Synthetic development now works without those assets;
  production job relocation/configuration is still separate work.
  Supplement preparation also requires its ignored local
  audit; see the gap-fill guide.
- Embedding recipes fingerprint source bytes. `.gitattributes` preserves LF
  for pipeline Python files; avoid changing a running worker's checkout or
  fingerprinted code. Cold native display tiles can take longer than cached
  tiles. The packaged executable needs its full directory and this checkout.
- If Windows reports `WinError 4551` loading ROCm, use
  [../frontend/SEARCH_TROUBLESHOOTING.md](../frontend/SEARCH_TROUBLESHOOTING.md).
  Historical security-setting observations are not a current machine diagnosis.
- A separate decision model and calibrated presence estimates remain research
  topics. The detector feedback loop uses observed box yield from inspected
  candidates; it cannot estimate statewide object prevalence. `scripts/doctor.ps1`
  provides read-only environment diagnostics. Configurable production data-root
  support remains discussed future work.
