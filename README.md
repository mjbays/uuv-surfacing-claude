# UUV Surfacing Planner

A Python implementation of the surfacing-scheduling algorithm from:

> J. G. Jimenez, E. N. Evans, M. J. Bays, D. J. Stilwell, M. Kim, H. Yetkin,
> **"Optimal UUV surfacing in uncertain environments with spatio-temporal
> maritime traffic"**, *Ocean Engineering* 341 (2025) 122464.

10.1016/j.oceaneng.2025.122464

The planner schedules **when and where** an unmanned underwater vehicle (UUV)
should surface for a GPS fix on its way to a goal, trading off accumulating
navigation uncertainty against the risk of colliding with surface vessels.
Maritime traffic is modelled as a separable spatio-temporal inhomogeneous
Poisson process fit to **real AIS data** from
[MarineCadastre](https://hub.marinecadastre.gov/).

## What it does

1. **`download_ais.py`** — downloads national daily AIS CSVs from NOAA and
   filters them to the Southern California area of operation (the paper's
   case study: waters between Los Angeles and Catalina Island).
2. **`model.py`** — fits the intensity `λ(s,t) = λ_s(s)·λ_t(t)`:
   - `λ_s`: fixed-bandwidth Gaussian KDE of vessel contacts (paper: 100 m).
   - `λ_t`: von Mises KDE over time-of-day (κ = 36 ≈ 10 min bandwidth).
3. **`safety.py`** — void-probability safety `ν = exp(-Λ)` (Eq. 7), the
   uncertainty diffusion `λ̃ = λ_s * g_σ` with `σ = 0.849·φ·d` (Eq. 8), and
   the Theorem 1 / Eq. (9) candidacy test (Laplacian integral > 0).
4. **`planner.py`** — builds the time-indexed multi-layer graph (Eqs. 17-18)
   and solves the product objective (Eq. 19)

   ```
   P* = argmin (|P|-1) · Σ d(p_i, p_{i+1}) / ν̃(N(p_{i+1}), τ_{i+1})
   ```

   exactly via a topological DP over the DAG, keeping the Pareto front of
   (number-of-legs, summed-cost) labels. Supports variable leg-speeds `W`
   and time-of-arrival windows (Section 5.2.2).
5. **`main.py`** — runs the four Section 6.3 scenarios and writes figures +
   a summary to `output/`.

## Quick start

```bash
pip install -r requirements.txt

# 1. Get real AIS data (downloads ~5 x 90 MB national files, filters to AO)
python download_ais.py 2018 1 1 5

# 2. Fit the model and plan all scenarios
python main.py
```

Outputs land in `output/`:
- `spatial_intensity.png` — vessel spatial intensity over the AO
- `temporal_intensity.png` — daily traffic rhythm
- `planned_paths.png` — the four planned surfacing paths
- `summary.txt` — surfacing schedules and statistics

A trivial `hello_world.py` is also included.

## Parameters (paper Table 1)

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Neighbourhood radius | r | 0.5 NM |
| Void-probability threshold | ε | 0.96 |
| Navigation CEP | φ | 10 % |
| Surface duration | Δt | 5 min |
| Admissible speeds | W | 1–3 kt (0.5 kt steps) |

All configurable in `config.py`.

## Notes & simplifications

- The candidate search is restricted to a corridor around the ingress→goal
  line (`SurfacingPlanner(corridor_buffer_nm=...)`) to keep the exhaustive
  search tractable on a laptop; widen it to search the full AO.
- The original paper fits its KDE with R's `stpp` package; here the spatial
  KDE is implemented with `scipy.ndimage` Gaussian smoothing on a grid,
  which is equivalent for a fixed bandwidth.
- AIS data is public NOAA data; downloads disable strict TLS verification
  because NOAA's chain occasionally fails on Windows.
# uuv-surfacing-claude
