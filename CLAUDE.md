# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python implementation of the surfacing-scheduling algorithm from Jimenez et al.
(2025), "Optimal UUV surfacing in uncertain environments with spatio-temporal
maritime traffic," *Ocean Engineering* 341, 122464. It schedules when and where an
unmanned underwater vehicle (UUV) should surface for a GPS fix en route to a goal,
trading off accumulating navigation uncertainty against collision risk with surface
vessels modelled from real AIS traffic data.

## Commands

```bash
pip install -r requirements.txt

# 1. Get real AIS data (downloads ~5 x 90 MB national NOAA files, filters to the AO)
python download_ais.py                # default: 2018-01-01..05
python download_ais.py 2018 1 1 5     # year month start_day end_day

# 2. Fit the model and plan all four scenarios
python main.py
```

There is no test suite, linter, or build step configured in this repo (no
`pytest`/`tox`/`pyproject.toml`). `main.py` auto-downloads AIS data via
`download_ais.build_dataset()` if `data/ais_socal.csv` is missing, so `python
main.py` alone is enough for a fresh checkout.

Outputs land in `output/`: `spatial_intensity.png`, `temporal_intensity.png`,
`planned_paths.png`, `summary.txt`.

## Architecture

Four-stage pipeline, each stage in its own module, wired together by `main.py`.
Every module maps directly to a section of the paper — keep that correspondence
in mind (and in comments) when modifying the math.

1. **`download_ais.py`** — streams national daily AIS zip CSVs from
   MarineCadastre/NOAA and filters rows to the Southern California area of
   operation (AO) bounding box defined in `config.AreaOfOperation`. Disables
   strict TLS verification (`_ssl_ctx`) because NOAA's cert chain occasionally
   fails on Windows; data is public so this is not a security concern here.
   Writes the filtered rows to `data/ais_socal.csv`.

2. **`model.py`** — fits the separable spatio-temporal Poisson intensity
   `λ(s,t) = λ_s(s)·λ_t(t)`:
   - `λ_s`: fixed-bandwidth Gaussian KDE of vessel contacts, implemented as a
     2-D histogram + `scipy.ndimage.gaussian_filter` (cheaper than a direct KDE
     sum, equivalent for fixed bandwidth). Result is a density in
     contacts/day/km².
   - `λ_t`: von Mises KDE over time-of-day (circular, period 24h; κ≈36 ≈ 10 min
     bandwidth), normalised to integrate to 1 over a day — all absolute traffic
     volume lives in `λ_s`, `λ_t` is purely a temporal shape.
   - All geometry uses a local East-North tangent-plane (ENU, km) projection
     about the AO centroid (`lonlat_to_xy` / `xy_to_lonlat`), not raw lon/lat,
     so distances and Gaussian convolutions are Euclidean.
   - `laplacian_field()` computes the discrete Laplacian of `λ_s`, used by the
     Theorem 1 candidacy test in `safety.py`.

3. **`safety.py`** (`SafetyEvaluator`) — per-location safety queries against the
   fitted model:
   - Void probability `ν = exp(-Λ)` (Eq. 7): probability a disk-shaped
     neighbourhood `N(p)` of radius `r` around a surfacing point is empty of
     vessels during the surface window.
   - Uncertainty diffusion (Eq. 8): `λ̃ = λ_s * g_σ`, where `σ = 0.849·φ·d` grows
     with the distance `d` travelled (and thus navigation error) since the last
     GPS fix — surfacing later in a leg is riskier because the vehicle's true
     position is less certain.
   - Theorem 1 / Eq. (9) candidacy test: a cell only qualifies as a surfacing
     candidate if the Laplacian integral over `N(p)` is positive (diffusing
     intensity must *decrease* safety there).
   - Heavy caching throughout (`_diffused`, `_mass_cache`, `_tmass`) because the
     planner queries safety on a very large number of graph edges; if you add
     new safety queries, follow the same memoization pattern keyed on
     quantised sigma/cell rather than recomputing per-call.

4. **`planner.py`** (`SurfacingPlanner`) — two steps (Section 5):
   - **Candidate generation**: samples a regular grid over the AO, restricted
     to a corridor around the ingress→goal line (`corridor_buffer_nm`, a
     tractability device, not part of the paper's algorithm — widen it to
     search the full AO) and capped at `max_candidates`. Keeps only cells
     passing `SafetyEvaluator.is_candidate`.
   - **Time-indexed graph + DP**: builds a time-expanded DAG (surfacing time
     discretised to 1-minute layers) implicitly — edges are generated on the
     fly rather than materialized — and solves it exactly with a topological
     dynamic program that keeps the *Pareto front* of `(n_legs, summed_cost)`
     labels per `(node, minute)` state, because the true objective is the
     **product** `(|P|-1) · Σ d(p_i,p_{i+1}) / ν̃(...)` (Eq. 19), which is not
     separable/additive — a normal shortest-path relaxation would be wrong.
     The product is only minimised once, at the goal, over all Pareto labels.
   - Edges enforce: admissible leg speeds `W`, the safety bound `ν̃ > ε`, an
     optional arrival time-of-arrival window (goal node only), max mission
     duration, and a forward-progress prune (each edge must strictly decrease
     distance-to-goal — disallows loitering/backtracking; this is a
     tractability prune, not from the paper).
   - `Candidate.idx` is only unique *within a single `plan()` call* — don't
     persist or compare candidate indices across calls/scenarios.

5. **`main.py`** — orchestrates the pipeline for the four Section 6.3 scenarios
   defined in `config.DEFAULT_SCENARIOS` (fixed 2kt; variable speed;
   variable-speed with two different time-of-arrival windows), renders the
   three PNGs, and writes `output/summary.txt`.

6. **`config.py`** — single source of truth for all tunables: `AreaOfOperation`
   (AO bbox + ingress/goal lon-lat), `PlannerParams` (paper's Table 1: `r`, `ε`,
   `φ` (CEP%), `Δt` surface duration, admissible speeds, KDE bandwidths, grid
   spacing, time step, max mission duration), `Scenario`/`DEFAULT_SCENARIOS`,
   and `Paths`. Change parameters here, not inline in the other modules.

## Notes & simplifications (intentional, not bugs)

- Candidate search is corridor-restricted for tractability on a laptop; the
  paper's algorithm itself does not require this.
- The original paper fits its spatial KDE with R's `stpp`; here it's
  histogram + `scipy.ndimage` Gaussian smoothing, equivalent for fixed
  bandwidth but worth knowing about if results are compared numerically
  against the paper.
- `download_ais.py` disables TLS hostname/cert verification by design (NOAA
  chain issues on Windows) — do not "fix" this as a security issue without
  checking with the user first, since it's a documented, deliberate tradeoff
  for this demo against public data.
