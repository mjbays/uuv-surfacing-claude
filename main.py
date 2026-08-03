"""End-to-end runner for the UUV surfacing planner.

Pipeline:
  1. Load (or download) real AIS data for the Southern California AO.
  2. Fit the separable spatio-temporal Poisson intensity model.
  3. For each scenario in config.DEFAULT_SCENARIOS, plan an optimal
     sequence of surfacings to the goal.
  4. Save plots (spatial intensity, temporal intensity, planned paths) and
     print a summary table.

Usage:
    python main.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AO, PARAMS, PATHS, DEFAULT_SCENARIOS
from model import fit_model, xy_to_lonlat, lonlat_to_xy
from config import NM_TO_KM
from safety import SafetyEvaluator
from planner import SurfacingPlanner


def load_ais() -> pd.DataFrame:
    """Load the filtered AIS CSV, downloading it first if it does not exist."""
    if not os.path.exists(PATHS.ais_csv):
        print("AIS data not found; downloading from MarineCadastre ...")
        from download_ais import build_dataset
        return build_dataset()
    print(f"Loading AIS data from {PATHS.ais_csv}")
    return pd.read_csv(PATHS.ais_csv)


def plot_model(model, safety, out_dir):
    """Render the fitted spatial and temporal intensities to PNG files."""
    # Grid cell centres -> lon/lat for geographic axes.
    lon_grid, lat_grid = np.meshgrid(model.xs, model.ys)
    lon, lat = xy_to_lonlat(lon_grid, lat_grid)

    # --- spatial intensity (log-scaled so faint shipping lanes are visible) ---
    fig, ax = plt.subplots(figsize=(7, 6))
    field, norm = _intensity_field_norm(model.lambda_s)
    pcm = ax.pcolormesh(lon, lat, field, shading="auto", cmap="turbo", norm=norm)
    fig.colorbar(pcm, ax=ax, extend="min",
                 label=r"$\lambda_s$ [contacts/day/km$^2$] (log scale)")
    ax.plot(AO.ingress_lon, AO.ingress_lat, "w^", ms=10, label="ingress")
    ax.plot(AO.goal_lon, AO.goal_lat, "r*", ms=14, label="goal")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="Southern California AO — vessel spatial intensity")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "spatial_intensity.png"), dpi=130)
    plt.close(fig)

    # --- temporal intensity (daily traffic rhythm) ---
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(model.t_grid_hr, model.lambda_t, "b-")
    ax.set(xlabel="Hour of day (UTC)", ylabel=r"$\lambda_t$ [1/h]",
           title="Vessel temporal intensity (typical day)", xlim=(0, 24))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "temporal_intensity.png"), dpi=130)
    plt.close(fig)


def plot_candidates(model, candidates, out_dir):
    """Overlay the candidate surfacing locations on the spatial intensity.

    This is the planner's *input*: every cell that passed the candidacy test
    (Eq. 9 plus void probability > epsilon at the lightest-traffic window),
    shown before any path optimisation. Candidates cluster in the dark,
    low-traffic gaps between the bright shipping lanes.
    """
    lon_grid, lat_grid = np.meshgrid(model.xs, model.ys)
    lon, lat = xy_to_lonlat(lon_grid, lat_grid)
    field, norm = _intensity_field_norm(model.lambda_s)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    pcm = ax.pcolormesh(lon, lat, field, shading="auto", cmap="turbo", norm=norm)
    fig.colorbar(pcm, ax=ax, extend="min",
                 label=r"$\lambda_s$ [contacts/day/km$^2$] (log scale)")

    # Candidate cells as small markers.
    c_lon = [c.lon for c in candidates]
    c_lat = [c.lat for c in candidates]
    ax.scatter(c_lon, c_lat, s=18, facecolors="none", edgecolors="white",
               linewidths=1.0, label=f"candidates (n={len(candidates)})")
    ax.plot(AO.ingress_lon, AO.ingress_lat, "w^", ms=11, markeredgecolor="black",
            label="ingress")
    ax.plot(AO.goal_lon, AO.goal_lat, "r*", ms=15, markeredgecolor="black",
            label="goal")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="Candidate surfacing locations over vessel intensity")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "candidates.png"), dpi=130)
    plt.close(fig)


def plot_paths(model, results, out_dir):
    """Render the four planned paths over the (log-scaled) spatial intensity."""
    lon_grid, lat_grid = np.meshgrid(model.xs, model.ys)
    lon, lat = xy_to_lonlat(lon_grid, lat_grid)
    field, norm = _intensity_field_norm(model.lambda_s)

    # One subplot per scenario, sharing the intensity background and colour map.
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    pcm = None
    for ax, res in zip(axes.ravel(), results):
        pcm = ax.pcolormesh(lon, lat, field, shading="auto", cmap="turbo",
                            norm=norm)
        if res.success and len(res.surfacings) >= 2:
            xs = [s[0] for s in res.surfacings]
            ys = [s[1] for s in res.surfacings]
            ax.plot(xs, ys, "-o", color="white", ms=6, lw=2.2,
                    markeredgecolor="black")
            # GPS/navigation error circles: CEP radius grows with the distance
            # travelled since the previous surfacing (CEP = phi * d), then a
            # surfacing resets it to ~0. Drawn at each arrival point.
            _draw_error_circles(ax, res.surfacings)
            for (lo, la, t) in res.surfacings[1:-1]:
                ax.annotate(f"{t:04.1f}h", (lo, la), color="white", fontsize=8,
                            fontweight="bold")
            ax.legend(loc="lower left", fontsize=7, framealpha=0.6)
        ax.plot(AO.ingress_lon, AO.ingress_lat, "w^", ms=11)
        ax.plot(AO.goal_lon, AO.goal_lat, "r*", ms=15)
        title = (f"{res.scenario}\n"
                 f"surfacings={res.n_surfacings}, "
                 f"dist={res.total_distance_nm:.1f} NM"
                 if res.success else f"{res.scenario}: {res.message}")
        ax.set_title(title, fontsize=9)
        ax.set(xlabel="Longitude", ylabel="Latitude")
    fig.suptitle("Optimal UUV surfacing paths — Southern California AO",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes((0.93, 0.12, 0.015, 0.76))
    fig.colorbar(pcm, cax=cax, extend="min",
                 label=r"$\lambda_s$ [contacts/day/km$^2$] (log scale)")
    fig.savefig(os.path.join(out_dir, "planned_paths.png"), dpi=130)
    plt.close(fig)


def _nm_to_deg(radius_nm: float, lat_deg: float) -> tuple[float, float]:
    """Convert a radius in NM to (lon_deg, lat_deg) half-extents at a latitude."""
    dlat = radius_nm / 60.0                                  # 1 NM = 1' latitude
    dlon = dlat / max(np.cos(np.radians(lat_deg)), 1e-6)
    return dlon, dlat


def _draw_error_circles(ax, surfacings):
    """Draw CEP (50%) and 2-sigma navigation-uncertainty circles at arrivals.

    The uncertainty accumulated on the leg into surfacing i is CEP = phi * d,
    where d is the leg distance since the previous GPS fix. We show the CEP
    circle (solid) and the 2-sigma circle (dashed, sigma = 0.849*CEP) to convey
    the position error the planner accounts for before each surfacing.
    """
    from matplotlib.patches import Ellipse

    cep_frac = PARAMS.cep_percent / 100.0
    for i in range(1, len(surfacings)):
        lo0, la0, _ = surfacings[i - 1]
        lo1, la1, _ = surfacings[i]
        x0, y0 = lonlat_to_xy(lo0, la0)
        x1, y1 = lonlat_to_xy(lo1, la1)
        d_nm = float(np.hypot(x1 - x0, y1 - y0)) / NM_TO_KM
        cep_nm = cep_frac * d_nm
        if cep_nm <= 0:
            continue
        sigma_nm = PARAMS.cep_to_sigma * cep_nm
        for r_nm, style, lbl in ((cep_nm, "-", "CEP (50%)"),
                                 (2 * sigma_nm, "--", r"2$\sigma$")):
            dlon, dlat = _nm_to_deg(r_nm, la1)
            ax.add_patch(Ellipse(
                (lo1, la1), width=2 * dlon, height=2 * dlat,
                fill=False, edgecolor="white", lw=1.1, ls=style, alpha=0.9,
                label=lbl if i == 1 else None))


def _intensity_field_norm(lambda_s):
    """Log-normalised intensity that reveals shipping lanes spanning several
    orders of magnitude (the dense port cells otherwise saturate a linear map).

    Returns (clipped_field, LogNorm). Values below vmin are floored so LogNorm
    stays valid; vmax saturates at the 99.5th percentile (cf. the paper, which
    caps the colour bar to keep low-traffic lanes visible).
    """
    from matplotlib.colors import LogNorm

    positive = lambda_s[lambda_s > 0]
    vmax = float(np.percentile(lambda_s, 99.5))
    # Floor at ~3 decades below vmax (or the data's small values, whichever is
    # higher) so faint lanes still resolve without amplifying empty water.
    vmin = max(vmax * 1e-3,
               float(np.percentile(positive, 5)) if positive.size else vmax * 1e-3)
    field = np.clip(lambda_s, vmin, vmax)
    return field, LogNorm(vmin=vmin, vmax=vmax)


def main():
    """Run the full pipeline: load data -> fit model -> plan -> plot/report."""
    os.makedirs(PATHS.output_dir, exist_ok=True)

    # 1. Real AIS data for the AO (downloaded on first run).
    df = load_ais()
    print(f"  {len(df):,} AIS contacts loaded.")

    # 2. Fit the separable spatio-temporal Poisson intensity. The integral of
    #    lambda_s over the AO recovers the average daily contact count.
    print("Fitting spatio-temporal intensity model ...")
    model = fit_model(df)
    avg_daily = float(np.sum(model.lambda_s) * model.cell_km ** 2)
    print(f"  model fit over {model.n_days} days; "
          f"~{avg_daily:,.0f} avg daily contacts in AO.")
    safety = SafetyEvaluator(model)

    # 3. Model figures (spatial + temporal intensity).
    print("Rendering model figures ...")
    plot_model(model, safety, PATHS.output_dir)

    # 4. Plan each scenario on the time-indexed graph.
    planner = SurfacingPlanner(model, safety)
    candidates = planner.candidate_locations()
    print(f"  {len(candidates)} candidate surfacing locations in corridor.")
    # Overlay the planner's candidate input on the intensity (pre-planning).
    plot_candidates(model, candidates, PATHS.output_dir)

    results = []
    print("\nPlanning scenarios:")
    for sc in DEFAULT_SCENARIOS:
        res = planner.plan(sc)
        results.append(res)
        if res.success:
            speeds = ", ".join(f"{w:g}" for w in res.leg_speeds_kt)
            print(f"  [{sc.label}] surfacings={res.n_surfacings}, "
                  f"dist={res.total_distance_nm:.1f} NM, "
                  f"obj={res.objective:.1f}, speeds=[{speeds}] kt")
        else:
            print(f"  [{sc.label}] {res.message}")

    # 5. Path figure + text summary.
    plot_paths(model, results, PATHS.output_dir)
    _write_summary(results, avg_daily, model)
    print(f"\nDone. Figures and summary written to '{PATHS.output_dir}/'.")


def _write_summary(results, avg_daily, model):
    """Write a human-readable results summary (schedules + stats) to disk."""
    lines = [
        "UUV Surfacing Planner — Results Summary",
        "=" * 44,
        f"AO: {AO.name}",
        f"Model: {model.n_days} days of AIS, ~{avg_daily:,.0f} daily contacts",
        f"Params: r={PARAMS.neighborhood_radius_nm} NM, "
        f"eps={PARAMS.safety_threshold}, CEP={PARAMS.cep_percent}%, "
        f"dt={PARAMS.surface_time_min} min",
        "",
    ]
    for res in results:
        lines.append(f"[{res.scenario}]")
        if res.success:
            lines.append(f"  surfacings      : {res.n_surfacings}")
            lines.append(f"  total distance  : {res.total_distance_nm:.2f} NM")
            lines.append(f"  objective       : {res.objective:.2f}")
            lines.append(f"  leg speeds (kt) : {res.leg_speeds_kt}")
            lines.append("  schedule (lon, lat, hour):")
            for (lo, la, t) in res.surfacings:
                lines.append(f"    ({lo:.4f}, {la:.4f})  @ {t:05.2f}h")
        else:
            lines.append(f"  {res.message}")
        lines.append("")
    path = os.path.join(PATHS.output_dir, "summary.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
