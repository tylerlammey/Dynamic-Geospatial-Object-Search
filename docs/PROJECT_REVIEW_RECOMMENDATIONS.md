# Project review and recommended higher-level tasks

Reviewed **2026-10-13**, against checkout commit `53eb5d22` and the local published catalogs. This is a recommendation report; none of the implementation work below has been applied.

## Overall recommendation

The project has a substantial working foundation: a completed statewide imagery collection, reproducible GeoRSCLIP embeddings, measured CPU approximate retrieval with original-vector rescoring, separate dated gap-fill data, and an offline desktop map. The best next investment is to make searches reliable, measurable, and useful across an entire investigation.

Prioritize reliable application state and collection integrity, establish a relevance evaluation set, and then add scoped searches, additional matches, and review feedback. Preserve the current data and model contracts. There is not enough evidence to justify replacing the embedding model, rebuilding the statewide embeddings, switching vector databases, or rewriting the tiler for speed.

## What was reviewed and verified

The review covered the project and frontend guides, configurations, acquisition and gap-fill workflows, tiling and model contracts, embedding/resume/publication code, exact and indexed retrieval, federation, benchmarking, desktop startup, HTTP service, imagery rendering and cache, UI state, launch/setup scripts, and existing synthetic/browser tests.

Read-only observations from the current local artifacts:

| Item | Observation |
| --- | --- |
| Base collection | Complete: 3,805 sources and 11,985,388 vectors |
| Gap-fill collection | Complete: 75 sources and 229,533 vectors |
| Combined searchable collection | 3,880 sources and 12,214,921 vectors |
| Base index | IVF-PQ, 11,985,388 rows; manifest snapshot matches the published base catalog |
| Base index size | 1,647,871,508 bytes, approximately 1.65 decimal GB |
| Base imagery storage | Approximately 114.906 decimal GB |
| Base embeddings folder, including its index and other files | Approximately 32.590 decimal GB |
| Entire supplement folder | Approximately 2.529 decimal GB |
| Frozen embedding compatibility | All four recorded core Python source hashes and all seven recorded dependency versions match this checkout/environment |
| Defined synthetic regressions | 63 backend tests and 49 frontend tests |

These observations verify catalogs, selected file statistics, and recorded fingerprints. They are not a new full checksum audit of every TIFF/vector bundle, a statewide visual audit, or a fresh GPU retrieval benchmark. Published benchmark numbers cited below come from the existing [search-index guide](nys-search-index.md).

Validation completed during this review:

- TypeScript validation with `tsc --noEmit` passed.
- All 14 PowerShell launch/setup/monitor scripts parsed without syntax errors.
- Node syntax checks passed for the Electron entry point, Vite configuration, and both browser verification scripts.
- Eleven selected tests that do not create filesystem fixtures passed: grid/progress behavior, federation and model compatibility, pilot selection, and frontend search-option validation.
- In-memory reproductions confirmed the HTTP exclusion-payload mismatch, weaker frontend saved-result validation, and three UI state/navigation issues described below. These checks did not send real searches or modify saved results.
- The two complete Python suites were attempted, but sandbox permissions prevented creating/accessing/cleaning temporary fixtures. Their full-suite results are **inconclusive**, not evidence that the project has widespread functional failures. No successful unrestricted rerun was completed.

No real GPU model was loaded, embedding/download/index build started, desktop service restarted, or user history/cache cleared during the review. The report is the only intended persistent project deliverable. Temporary fixture directories from the blocked test attempts may remain; they were not deleted after the instruction to preserve existing files.

## Preserve these existing strengths

- Keep the frozen base imagery and provenance at their existing paths. Keep supplements separate and preserve acquisition dates independently of release years.
- Keep native RGB windows, masks, the 256/192 grid, and the existing model/preprocessing/normalization contracts.
- Preserve atomic shard bundles, globally qualified row identities, exact search, and original-vector rescoring.
- Preserve collection and job-wide GPU ownership, graceful pause, Windows ROCm transfer behavior, and the prohibition on silent CPU inference fallback.
- Preserve authenticated loopback access, the sandboxed Electron renderer, offline imagery, path containment, bounded rendering, and frontend cache accounting.

The recommendations should extend these mechanisms rather than bypass them.

## Prioritized task map

**P1** means the next foundation work; **P2** means the next capability or operational improvement; **P3** means conditional work after the earlier foundations. Size is relative implementation scope, not a calendar estimate.

| Task | Higher-level outcome | Priority | Size | Main dependencies |
| --- | --- | --- | --- | --- |
| 1 | Reliable search, selection, and recovery workflows | P1 | Medium | None |
| 2 | Consistent collection, snapshot, and saved-result integrity | P1 | Medium | None |
| 3 | Measured relevance and retrieval quality | P1 | Medium | None; expands with tasks 4–6 |
| 4 | Persistent investigation sessions and additional matches | P2 | Large | 1, 2; informed by 3 |
| 5 | Geographic and acquisition-date search controls | P2 | Large | 2, 3, 4 |
| 6 | Review feedback, diverse results, and search by example | P2 | Large | 3, 4 |
| 7 | Trustworthy coverage and durable display-cache behavior | P1/P2 | Medium | 2 |
| 8 | One environment check and configurable job discovery | P2 | Medium | 2 |
| 9 | Safe storage coordination and artifact lifecycle | P2 | Medium/Large | None; supports 4, 8, 12 |
| 10 | Repeatable automated regression and integration checks | P1 | Medium | Starts immediately; accompanies every task |
| 11 | Clearer service/UI boundaries and less implicit state | P2 | Medium | Characterization tests from 10 |
| 12 | Durable findings, exports, and recovery | P2 | Medium | 2, 4, 9 |
| 13 | Verifiable desktop releases and installation | P3 | Large | 8, 10, 11 |
| 14 | A bounded decision-model loop with explicit stopping criteria | P3 | Large | 1–6, 10, 12 |

## Task 1 — Make search and selection workflows recover reliably

**Outcome:** A temporary service failure, an empty result set, or reopening a bookmark should not leave the application unusable or showing contradictory information.

**Why this matters now:** Three issues were confirmed by executing the relevant current UI functions in memory:

1. If the progress request in `pollSearch()` rejects, execution exits before scheduling another poll or clearing `state.task`. The generic error handler displays a message, but the search remains marked active and its controls remain disabled.
2. `loadResults()` replaces the results array but does not clear the prior selection when the new results are empty. The previous chip can remain selected while the application reports zero matches.
3. A bookmarked search chip retains its old rank. `renderSelection()` treats that rank as membership in the current search and enables navigation. With no current result list, its navigation callback passes `undefined` to `select()`; with a different list, it can navigate unrelated results.

**Recommended scope:** Introduce explicit task states and distinguish a chip's original search rank from its membership in the currently displayed result set. Add bounded retry/backoff, reconnect/reconcile behavior, and a visible way to recover an interrupted poll. Reset results, selection, coverage, and pagination together. Consider cancellation of frontend-owned searches, with safe worker acknowledgement and lock release, as part of this lifecycle rather than an isolated button.

**Completion criteria:** Transient polling errors recover without duplicating a query; terminal failures release UI busy state; empty results clear obsolete selection; bookmarks can be inspected independently of search history; rapid map selections do not surface expected aborts as user errors. Exercise these transitions through browser fixtures as well as unit tests.

**Evidence:** [UI state and polling](../frontend/ui/main.ts), especially `pollSearch`, `loadResults`, `renderSelection`, and `select`; [worker lifecycle](../frontend/service/server.py), especially `query_running` and `search_progress`.

## Task 2 — Strengthen collection, snapshot, and saved-result integrity

**Outcome:** Every reopened result identifies the dataset, source window, model contract, and searched snapshot consistently, and explicit base-only operation remains usable when optional supplement state is unavailable.

**Current gap:** `Application.saved_backend()` validates per-collection fingerprints, published shards, bundle identities, and original metadata rows. `Application.saved()` for frontend JSON checks only the base run fingerprint before returning the stored body. An in-memory check returned a nonexistent shard and a mismatched supplement fingerprint through that frontend path. This is a consistency and provenance gap, not a demonstrated remote exploit.

There is also a base-only availability issue visible in the control flow: application startup initializes the combined imagery inventory before the base inventory, and several search/preload checks consult combined status regardless of the requested scope. A malformed optional supplement can therefore obstruct explicitly base-only paths. This failure scenario was reviewed statically; the actual supplement was not damaged to test it.

**Recommended scope:** Define a versioned result/session schema and a shared metadata-resolution validator for frontend results, CLI imports, bookmarks, and exports. Persist per-dataset snapshot signatures, searched shard/source identities, selected scope, query controls, and qualified IDs. Treat older records through explicit adapters. Resolve selected collections before status checks and preload; initialize the base independently and expose optional supplement errors separately. Retain strict rejection of corrupt data when that data is selected.

**Completion criteria:** Frontend and CLI results reject the same identity mismatches; supplement fingerprints are checked; base-only imagery/search works with missing or invalid optional supplement metadata; historical partial searches show their recorded coverage, or clearly identify coverage as unavailable/approximate. Do not infer an old search's exact snapshot from today's catalog.

**Evidence:** [saved-result and startup paths](../frontend/service/server.py), [retrieval/preload scope](../frontend/service/retrieval.py), [collection adapters](../src/geospatial_search/gapfill.py), and [federated CLI output](../src/geospatial_search/search_federated.py). The federated CLI currently records counts/fingerprints but not the frontend's `searched_source_uris` list.

## Task 3 — Establish a relevance evaluation set and repeatable performance baseline

**Outcome:** Improvements are judged by whether users find useful locations, as well as by whether ANN reproduces exact vector ranking.

**Why this is the highest-value product foundation:** The existing benchmark is strong evidence for the chosen index. It compares against exact ranking and documents difficult cases. However, agreement with exact GeoRSCLIP neighbors does not establish that those neighbors depict the requested object. The current report uses 12 text queries; the documented Balanced worst-case recall@500 is 88.6% for `swimming pool`. Those measurements should not be generalized into detection accuracy or broad relevance guarantees.

**Recommended scope:** Create a versioned query set covering common searches, rare/small objects, confusing lookalikes, seasonal variation, base and supplement imagery, and difficult negative cases. Collect human relevance labels with uncertainty and duplicate-location labels. Split development/tuning queries from held-out evaluation. Track precision or graded relevance at useful ranks, useful unique locations per review page, and review effort. Measure object recall only on areas with independently established ground truth.

Retain exact-versus-ANN recall as a separate metric. Extend performance measurements to cold/warm startup, text encoding, index validation/load, supplement scan, rescoring, metadata reads, source verification, and first usable preview. Repeat trials with varied mode ordering and record hardware/cache conditions. Keep sensitive image/location evidence in the existing ignored job area; publish only suitable synthetic fixtures and aggregate summaries.

**Completion criteria:** A reproducible evaluation artifact explains labels, query split, corpus snapshot, and metrics; baseline results exist before ranking changes; tuning does not use the held-out set; latency reports distinguish retrieval from complete user-visible response time.

**Evidence:** [benchmark implementation](../src/geospatial_search/benchmark_search_index.py), [measured index performance and caveats](nys-search-index.md), and [existing ANN regressions](../tests/test_search_index.py).

## Task 4 — Turn isolated queries into investigation sessions

**Outcome:** Users can ask for more unseen matches, refine a search, and resume an investigation without rebuilding their own seen-ID list or losing their work.

**Current gap:** The retrieval boundary already accepts effort controls and qualified seen IDs, but the UI submits a new independent search and has no additional-match action. Frontend result retention deletes records beyond the latest 30 searches, so that history is unsuitable as the sole durable investigation store.

There is a confirmed contract mismatch: the validator accepts 20,000 seen IDs, while the HTTP handler rejects bodies larger than 32,768 bytes. Compact JSON using real base shard identifiers measured approximately **302,833 bytes for 5,000 IDs** and **1,212,783 bytes for 20,000 IDs**. The latter was rejected by the actual handler in memory before reaching `start_search()`. Even one full 5,000-result batch cannot be submitted as exclusions through that endpoint.

**Recommended scope:** Add a session identity with immutable searched snapshot, query iterations, selected scope, review state, and server-maintained qualified seen IDs. Provide “more matches,” effort escalation, and query reformulation. Accumulate results with explicit iteration/rank context rather than treating every batch as the same ranking. Prefer sending a session identifier over resending a growing exclusion list; make any direct-list byte limits and count limits consistent and documented. Persist chosen investigations separately from disposable query caches.

**Completion criteria:** Repeated additional-match requests do not return previously seen qualified rows; the advertised exclusion capacity works through HTTP; sessions resume after restart; snapshot changes are detected; an empty or short ANN batch is not mislabeled as proof that no relevant objects remain. Session retention and removal are explicit user actions.

**Evidence:** [search request validation](../frontend/service/retrieval.py), [HTTP body limit](../frontend/service/server.py), [query submission](../frontend/ui/main.ts), [federated exclusions](../src/geospatial_search/federated.py), and [history pruning](../frontend/service/search_worker.py).

## Task 5 — Add geographic and acquisition-date search scope

**Outcome:** Users can search a drawn area, current map extent, or chosen region and distinguish imagery by actual acquisition date.

**Why this improves the product:** The application is a geographic search tool, but its current text request has no spatial filter. Users can pan to a region while still receiving statewide matches. Dataset selection is currently a base-only toggle; the backend already preserves dates and WGS84 chip geometry, which provide a foundation for more precise scope.

**Recommended scope:** Add a clearly visible area-of-interest selector and date/dataset filters with specified geometry rules: chip-center containment, footprint intersection, or another explicitly chosen rule. Build a compact derived spatial eligibility catalog tied to collection snapshots. Extend exact retrieval to eligible rows and ANN retrieval to handle filtering before final ranking, with adaptive candidate expansion or an appropriate restricted exact path for small areas.

Do not merely filter the statewide top-k after retrieval: that can return too few or miss the best matches inside the region. Keep native source grids and globally qualified IDs; display reprojection must not redefine retrieval eligibility. Store the scope in history, sessions, and exports.

**Completion criteria:** Results satisfy the chosen spatial/date rules; small-area results can be checked against an exact restricted baseline; edge cases cover all three UTM zones and supplement boundaries; stale spatial catalogs are rejected; the UI communicates that “2021 release” is different from “acquired in 2021.”

**Evidence:** [current request fields](../frontend/service/retrieval.py), [qualified collection metadata](../src/geospatial_search/gapfill.py), [WGS84 footprints](../src/geospatial_search/tiling.py), and [current map/search controls](../frontend/ui/main.ts).

## Task 6 — Improve review efficiency with feedback, diverse locations, and examples

**Outcome:** Users spend less time reviewing overlapping chips and can guide the search toward the visual concept they actually intend.

**Current limitation:** The overlapping grid and provider buffers intentionally retain multiple views of the same location. Screen-space clustering makes them navigable, but does not increase location diversity in a top-ranked batch. The application offers bookmarks, but no relevance labels or search-by-example workflow.

**Recommended scope:** Add relevant / irrelevant / uncertain labels and optional notes, linked to qualified chip IDs and sessions. Offer an optional location-diverse presentation using footprint overlap or geographic grouping, while preserving all underlying raw matches, scores, and identities. Measure the tradeoff between unique locations and useful alternate views before choosing grouping defaults.

Start search by example with a selected existing embedding row: this can use its original vector without running a new image model. Define handling of map-inspected windows that have no published embedding separately. Evaluate simple feedback-based query refinement and any optional reranking on the held-out relevance set before exposing it as an improvement. Keep base cosine scores available and label refined scores separately.

**Completion criteria:** Users can reopen labels and notes; grouping is reversible and never deletes underlying matches; example queries preserve model/snapshot compatibility; feedback improves measured review utility without hiding losses for small or ambiguous targets. No statewide re-embedding is required for the initial version.

**Evidence:** [overlap policy](nys-pipeline.md), [screen-space result clustering](../frontend/ui/main.ts), [original-vector candidate scoring](../src/geospatial_search/search_index.py), and [retrieval extension boundary](../frontend/service/retrieval.py).

## Task 7 — Make coverage and display-cache behavior trustworthy across restarts

**Outcome:** Coverage labels mean what they say, and prepared imagery remains correct after cache transitions, scope changes, and application restarts.

**Current gap:** The UI's “Complete coverage” label is derived from collection completion, while the overlay draws source bounding rectangles. Complete source processing is not proof of valid imagery/searchable chips at every location, and bounding rectangles do not represent masks or the supplement's restricted chip eligibility. The gap-fill guide explicitly limits its audit to two interior holes.

A cache lifecycle risk is also visible statically. `TileRenderer` starts with `display_epoch = 0`; low-zoom fallback tiles can be written under the combined inventory's `tiles-0` namespace using the old base overview. Preparation increments the epoch in memory, but a subsequent service restart resets it to zero and can find those older fallback tiles. The request's display revision does not change the server's cache key. This scenario needs a restart regression; no real cache was changed to test it.

**Recommended scope:** Distinguish downloaded source coverage, valid-pixel coverage, published searchable chip coverage, and a specific search's snapshot. Use “collection complete” for processing completion. Add derived mask/eligibility summaries and an explicit overview of remaining coverage limitations. Bind tile cache identity to a durable overview generation/content identity and selected scope. Keep overview preparation/status separately associated with base and combined renderers.

**Completion criteria:** Prepare → switch scope → restart produces the same imagery as a fresh correct render; old fallback tiles cannot mask completed supplements; overview preparation operates on the requested scope; base pixels retain precedence; masks, dates, and unknown/uncovered areas remain visible and understandable. Preserve the recently verified progressive zoom behavior.

**Evidence:** [coverage rendering and labels](../frontend/ui/main.ts), [tile cache keys and fallback overview](../frontend/service/imagery.py), [overview publication](../frontend/service/overview.py), [overview orchestration](../frontend/service/server.py), and [limits of the gap audit](nys-gapfill.md).

## Task 8 — Provide one environment check and configurable job discovery

**Outcome:** A user or developer can determine why the app is ready or blocked without starting a costly job, changing the environment, or moving the dataset.

**Current gap:** Job paths are repeated across Python modules, service classes, desktop startup, and PowerShell launchers. The desktop package still depends on the checkout and its Python environment. Python requirement ranges can install versions different from those recorded in a frozen embedding recipe, even though the current installed versions match.

**Recommended scope:** Add a read-only diagnostic command that checks selected paths, manifests/catalogs, model cache availability, dependency compatibility, optional Faiss loading, index snapshot, storage headroom, overview readiness, and lock ownership. Distinguish “not checked,” “optional unavailable,” and “incompatible.” Make GPU runtime probing an explicit bounded check that does not load GeoRSCLIP or compete with an active model.

Introduce one shared job-root/runtime configuration consumed by CLI, frontend, and launchers, with the existing location as the default. This should allow another checkout to reference the existing job **without relocating it**. Document/lock a tested Python dependency set separately from hardware-specific ROCm installation. Compare relevant installed versions with recorded recipes; do not automatically upgrade the live environment.

Correct the gap-fill resume discrepancy: its guide says existing manifests allow resume without preparation, but `download_gapfill.main()` always calls `prepare()`, reads the ignored audit, and fetches the provider index. Separate validated manifest reuse from explicit re-preparation, or document the actual requirement clearly.

**Completion criteria:** One command explains readiness without writing pipeline artifacts; default paths remain unchanged; configured roots work from another working directory/checkout; compatibility mismatches are actionable; an existing supplement download can resume using its preserved validated provenance according to the documented contract.

**Evidence:** [path defaults](../src/geospatial_search/paths.py), [service path construction](../frontend/service/server.py), [retrieval path construction](../frontend/service/retrieval.py), [desktop runtime discovery](../frontend/desktop/main.cjs), [setup dependency installation](../scripts/setup-nys.ps1), and [supplement preparation/resume](../src/geospatial_search/download_gapfill.py).

## Task 9 — Coordinate storage across processes and manage derived artifacts

**Outcome:** The shared job cap remains meaningful when separate supported writers operate concurrently, and expendable artifacts can be managed without threatening source data or research evidence.

**Current risk:** `Budget` captures a filesystem inventory at construction and coordinates its own operations with a `threading.RLock`. That protects threads sharing one object, but not independent processes or separate Budget instances. Download, index build, and query output use different ownership locks. Their accounting can become stale relative to each other.

An entirely in-memory demonstration created two independent 100-byte budget accounts. Each accepted/accounted 60 bytes; neither observed the other's allocation. No bytes were actually written. This confirms the accounting limitation, not an observed 300 GB cap breach on this machine. The existing supplement budget test shares one object and does not cover this case.

**Recommended scope:** Introduce brief job-wide allocation/reservation transactions with shared accounting, reconciliation, and crash recovery. Define lock ordering so storage protection cannot deadlock GPU or collection ownership. Include staged files and publication overlap. Add subprocess tests near the cap, including writer failure and externally changed usage.

Add an artifact inventory with protected / durable user evidence / reproducible derived output categories. Support an explicit dry-run cleanup plan for obsolete index generations, abandoned staging, old logs, and disposable previews. Keep important overviews from being casually evicted by small tile requests within the frontend cap. Model-worker and per-query logs need a retention policy; current search-result pruning does not also prune all per-task log directories.

**Completion criteria:** Separate writers cannot exceed the configured software budget through independent reservations; failures reconcile accurately; source/provenance/bundles and durable investigations are excluded from cleanup; the user can inspect planned removals before accepting them; cache-pressure tests cover failed replacement and overview availability.

**Evidence:** [Budget implementation](../src/geospatial_search/download_nys_naip.py), [scoped supplement budget](../src/geospatial_search/gapfill.py), [index build ownership/publication](../src/geospatial_search/build_search_index.py), [frontend LRU](../frontend/service/storage.py), and [query retention](../frontend/service/search_worker.py).

## Task 10 — Make regression checks repeatable and automatic

**Outcome:** Ordinary changes have a fast, isolated validation path, and state/concurrency failures are caught before they reach the real dataset.

**Current strengths and gaps:** The repository has substantial meaningful synthetic coverage and two real-imagery browser checks. No tracked CI workflow was found. The browser checks depend on local imagery and installed Edge, and intercept search/model/history actions. That is appropriate for protecting the live job, but needs complementary synthetic end-to-end checks.

The standard ANN fixture has 600 vectors. Default candidate floors exceed that total and its two IVF partitions are fully probed, so default equality tests intentionally exercise complete candidate rescoring more than realistic approximate selection. Preserve those tests and add cases that exercise candidate omission, filtering, and effort tradeoffs.

**Recommended scope:** Add an isolated CPU synthetic test environment, TypeScript and script checks, and an automated browser fixture service that needs no NYS imagery or GPU checkpoint. Add regressions for tasks 1, 2, 4, 7, and 9: connection failures, empty results, bookmarks from other searches, HTTP-sized exclusion payloads, corrupt optional supplements with base-only operation, cache restart generations, and concurrent budget accounts. Include a small real subprocess/service lifecycle test rather than relying only on mocked worker launches.

Keep full GPU smoke tests and real TIFF/browser checks as an explicit local validation tier. CI must never run the statewide pipeline, access private imagery, clear real history, or install packages into the working inference environment. Make fixture roots configurable and diagnostic failures clear; the sandbox failures during this review illustrate why execution constraints should be distinguishable from product regressions.

**Completion criteria:** A fresh clone can run the offline validation tier; checks run automatically for changes; no production state is touched; approximate ranking tests cover nontrivial candidate selection; Windows locking/process behavior has a dedicated tier; test reports state which GPU/data checks were skipped.

**Evidence:** [backend tests](../tests/), [frontend tests](../frontend/tests/), [ANN fixtures](../tests/test_search_index.py), [browser verification](../frontend/tests/verify-ui.mjs), and [zoom verification](../frontend/tests/verify-zoom.mjs).

## Task 11 — Clarify service and UI boundaries without destabilizing frozen recipes

**Outcome:** New capabilities can be added without accumulating global substitutions, implicit UI state, or incompatible copies of the same contract.

**Current pressure points:** The HTTP `Application` handles imagery, search/model processes, history/import validation, bookmarks, cleanup, and overview orchestration. `main.ts` combines tile scheduling, map overlays, results, polling, history, settings, and resize behavior. The supplement embedding adapter temporarily replaces engine functions; frontend retrieval replaces `search_text.tqdm`; settings behavior relies on two listeners plus a queued microtask. These choices work in their current scoped processes, but increase the cost of reasoning about new session and filtering behavior.

**Recommended scope:** Extract frontend API/types, task state, map/tile handling, result selection, and dialogs into cohesive modules. Separate service responsibilities around collection discovery, result resolution, owned worker lifecycle, and persisted state. Centralize compatibility keys and schema adapters. Prefer explicit progress callbacks and collection/reader adapters to mutable module globals.

Start with the frontend and orchestration layers outside the four fingerprinted core files. Any later core-engine refactor must have characterization tests and an explicit versioned compatibility plan. Existing published bundles and their recorded source hashes must remain preserved; a resume-incompatible recipe belongs in a distinct output directory. Do not weaken validation to make refactoring easier.

**Completion criteria:** Shared contracts have one maintained definition; worker lifecycle and result validation are independently testable; scope does not depend on unrelated module mutations; existing offline and browser checks pass; loading/searching the frozen collections remains compatible.

**Evidence:** [service orchestration](../frontend/service/server.py), [UI implementation](../frontend/ui/main.ts), [retrieval progress substitution](../frontend/service/retrieval.py), [supplement engine adapter](../src/geospatial_search/embed_gapfill.py), and [recipe source/dependency fingerprints](../src/geospatial_search/embed_georsclip.py).

## Task 12 — Preserve findings and make them portable

**Outcome:** The useful result of a search is a durable, attributable finding, not just a card in a recent-results list.

**Current gap:** CLI searches produce JSON and labeled images; frontend state provides recent searches and bookmarks. There is no dedicated reviewed-findings collection with notes, export schema, or recovery/import workflow. Bookmarks preserve client-provided chip data rather than a fully resolved evidence record.

**Recommended scope:** Add a durable findings set linked to investigation sessions, with reviewed status, notes, qualified identity, source window, dataset, acquisition date, release year, query/iteration context, and original score. Export geographic findings as GeoJSON and a compact tabular format, optionally with a selected contact sheet/report. Separate observed chip footprints from manually marked object locations; the model retrieves chips and does not determine an object's exact position.

Store pipeline/export artifacts under the existing job and budget; keep only appropriate small frontend state in its existing area. Include attribution and model citation, and inspect applicable imagery/model sharing conditions before distributing actual images or sensitive locations. Add a backup/restore manifest for user findings/settings and preserved provenance, distinguishing these from regenerable caches. Import by validating identity against the selected job rather than trusting absolute paths from another machine.

**Completion criteria:** Export/import round trips preserve identity, dates, geometry conventions, review status, and notes; findings survive recent-history pruning; clearing disposable history does not erase durable findings; backup contents are documented; coordinate outputs use EPSG:4326 with longitude first.

**Evidence:** [CLI result rendering/output](../src/geospatial_search/search_text.py), [federated result provenance](../src/geospatial_search/search_federated.py), [bookmark persistence](../frontend/service/server.py), [query history retention](../frontend/service/search_worker.py), and [model citation](../CITATION.cff).

## Task 13 — Make desktop releases verifiable and installation explicit

**Outcome:** Users know which code/UI/service they are running, what external data/runtime they need, and whether the application is ready before opening a search.

**Current limitation:** The Windows package is a directory build, includes the service/UI, and still relies on the repository and its `.venv`. Packaged resources and checkout code can be updated separately. The launch script checks UI timestamps, but does not express a complete version relationship among packaged UI, service, backend, and runtime.

**Recommended scope:** After job discovery is centralized, define the supported delivery model: a clearly documented checkout application, or a relocatable desktop package with explicit runtime/data selection. Keep the large dataset external and immutable. Add a build manifest with commit, UI/service versions, compatible backend contract, and runtime requirements. Show this information in diagnostics/About and validate mismatches at startup.

Create a packaging smoke test using a synthetic job and a separately configured interpreter, including paths with spaces and missing optional assets. If distribution is intended, plan signing, license/attribution inclusion, and an explicit update/rollback process. Preserve local-only networking and owned-process shutdown. Do not add cloud hosting or automatic runtime upgrades merely to improve packaging.

**Completion criteria:** A packaged app can be tested against a documented independent installation layout; incompatible resource/runtime combinations fail clearly; release identity is visible; updates preserve user state and frozen data; the full package directory dependency is explicit until a supported alternative exists.

**Evidence:** [package configuration](../frontend/package.json), [Electron startup/resource selection](../frontend/desktop/main.cjs), [launcher rebuild detection](../frontend/scripts/launch.ps1), and [current packaging requirements](../frontend/README.md).

## Task 14 — Add a decision-model loop only after evaluation and session controls exist

**Outcome:** Optional automation can help review a bounded investigation while remaining measurable, interruptible, and faithful to the underlying evidence.

**Why defer it:** The current interface has useful retrieval primitives, but not durable sessions, human relevance ground truth, transport capacity for long seen-ID lists, or agreed stopping rules. Adding a decision model first would automate those gaps and make its apparent success difficult to measure.

**Recommended scope:** Define a small action contract: inspect a candidate/context, record relevant/irrelevant/uncertain, request another bounded batch, increase effort, or suggest a revised phrase. Attach every action to the selected session and immutable corpus snapshot. Specify limits for candidates reviewed, iterations, elapsed time, and any model cost before execution. Support stop/resume and a human review trail.

Define stopping criteria using held-out evaluation and observed relevance yields. A low similarity score, an empty approximate batch, or “no positives in this batch” alone does not prove that the geographic area contains no target objects. Compare automation against human-assisted search and simple feedback baselines. Keep automatic model replacement, source modification, re-embedding, and publication outside the action contract.

**Completion criteria:** Held-out measurements show an improvement in useful findings or review effort; all decisions trace to visible chips and provenance; seen IDs remain dataset-qualified; budgets and stopping rules are enforced; uncertain classifications remain reviewable; an interrupted loop resumes without duplicate review or ownership races.

**Evidence:** [future decision interface and limitations](nys-search-index.md), [deferred product direction](PROJECT_STATE.md), [retrieval boundary](../frontend/service/retrieval.py), and [worker completion acknowledgement](../frontend/service/server.py).

## Suggested implementation sequence

1. **Stabilize the existing app:** tasks 1 and 2, the cache-generation portion of 7, and targeted automated regressions from 10. These address reproducible issues and contract risks without changing the model or corpus.
2. **Establish the quality baseline:** task 3, while starting environment diagnostics from 8. Agree on what counts as a useful finding before tuning ranking or adding automation.
3. **Build the investigation workflow:** tasks 4 and 5, then task 6. Record session scope and reviewed evidence from the start, using the integrity mechanisms in task 2.
4. **Make the workflow sustainable:** tasks 9 and 12, with incremental modularization from 11 and the coverage interpretation work in 7. Bring storage coordination forward before introducing additional concurrent writers.
5. **Expand delivery or automation only when needed:** task 13 if other users need independent installation; task 14 only after its evaluation and stopping gates are met.

If only a few substantial tasks can be funded, choose **reliable workflows**, **collection/result integrity**, **relevance evaluation**, and **investigation sessions** first. They address current defects and create the strongest basis for deciding which later features are worth building.

## Work to defer unless new evidence changes the decision

- **Statewide re-embedding or model replacement:** first establish semantic relevance failures and compare alternatives on a small separately versioned evaluation set.
- **Replacing IVF-PQ with another database/index:** the current implementation has measured speed/recall benefits, fits this machine, and preserves an exact baseline. New retrieval requirements or profiling should justify migration.
- **A C++ tiler or speculative GPU/runtime optimization:** the existing [embedding measurements](nys-embedding-performance.md) attribute most production runtime to inference, with little reader wait. The corpus is already embedded.
- **New imagery releases or additional supplements:** audit actual coverage/relevance needs, dates, provenance, and shared storage first. The completed gap supplement does not authorize another acquisition project.
- **Cloud services, remote API access, or collaboration infrastructure:** the current product is an offline local desktop. These would create a separate deployment/data-sharing scope and are not prerequisites for the recommendations above.
- **Broad rewrites:** use concrete behavior tests and incremental boundaries. Preserve the frozen recipes and proven data contracts while improving the application around them.

## Evidence confidence and remaining verification

| Finding | Confidence established in this review | Next verification before implementation |
| --- | --- | --- |
| HTTP body limit versus 20,000 seen IDs | Confirmed with real identifier sizes and the current handler in memory | Authenticated synthetic HTTP integration at count/byte boundaries |
| Frontend saved results have weaker validation than CLI imports | Confirmed through the current `saved()` method with an in-memory fake record | Tampered/stale result fixtures covering both datasets and legacy formats |
| Poll failure leaves active UI task; empty results retain selection; bookmark navigation can receive an undefined row | Confirmed by running extracted current UI functions in memory | Full browser interaction regressions and recovery tests |
| Independent Budget accounts cannot enforce one shared cap | Confirmed in memory; concurrency risk supported by writer/lock structure | Separate-process writes near a synthetic cap; no production stress test |
| Invalid optional supplement can obstruct base-only paths | Static control-flow finding | Synthetic corrupt/missing supplement initialization and query tests |
| Restart can reuse low-zoom fallback tiles from epoch zero | Static cache-key/lifecycle finding | Synthetic prepare/restart/fallback regression with distinguishable pixels |
| Gap-fill resume always performs preparation despite the documented manifest-reuse claim | Static implementation/documentation mismatch | Offline manifest-resume test without provider access or audit regeneration |
| Proposed spatial search, labels, examples, exports, and decision loop | Product recommendations, not measured improvements | Baseline evaluation and explicit scope/acceptance decisions |

The complete Python suites and real browser/GPU integration should be rerun in an authorized suitable environment before shipping implementation changes. Historical passing counts in project documentation are useful context, but were not treated as fresh test results for this report.
