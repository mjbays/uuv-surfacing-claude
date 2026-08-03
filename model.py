"""Spatio-temporal Poisson intensity model of maritime traffic.

Implements Section 3 of Jimenez et al. (2025): a separable inhomogeneous
Poisson process  lambda(s, t) = lambda_s(s) * lambda_t(t)  where

  * lambda_s is a fixed-bandwidth Gaussian KDE of AIS vessel contacts,
    scaled so its integral over the AO equals the average number of daily
    ship contacts (contacts / day / km^2);
  * lambda_t is a von Mises KDE over time-of-day (period 24 h), normalised
    to integrate to 1 over a day (a temporal probability density).

Geometry is handled on a local East-North tangent plane (km) so that
distances and convolutions are Euclidean, matching the paper's NED frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, laplace
from scipy.special import i0

from config import AO, PARAMS, NM_TO_KM


# --------------------------------------------------------------------------
# Local tangent-plane projection (equirectangular about the AO centre)
# --------------------------------------------------------------------------
_R_EARTH_KM = 6371.0088


def lonlat_to_xy(lon, lat):
    """Project lon/lat (deg) to local East-North (km) about the AO centre."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    x = np.radians(lon - AO.lon0) * _R_EARTH_KM * np.cos(np.radians(AO.lat0))
    y = np.radians(lat - AO.lat0) * _R_EARTH_KM
    return x, y


def xy_to_lonlat(x, y):
    """Inverse of :func:`lonlat_to_xy`: tangent-plane km back to lon/lat deg."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lat = np.degrees(y / _R_EARTH_KM) + AO.lat0
    lon = np.degrees(x / (_R_EARTH_KM * np.cos(np.radians(AO.lat0)))) + AO.lon0
    return lon, lat


@dataclass
class SpatioTemporalModel:
    """Fitted intensity model evaluated on a regular ENU grid."""

    xs: np.ndarray              # grid East coordinates [km] (1-D, length nx)
    ys: np.ndarray              # grid North coordinates [km] (1-D, length ny)
    lambda_s: np.ndarray        # spatial intensity [contacts/day/km^2], (ny, nx)
    cell_km: float              # grid cell size [km]
    t_grid_hr: np.ndarray       # time-of-day samples [h] (1-D)
    lambda_t: np.ndarray        # temporal density [1/h], integrates to 1 over day
    n_days: int                 # number of distinct days used to fit the model

    # ---- temporal queries -------------------------------------------------
    def temporal_mass(self, t0_hr: float, dt_min: float) -> float:
        """Integral of lambda_t over [t0, t0 + dt] with day wrap-around."""
        dt_hr = dt_min / 60.0
        t = (self.t_grid_hr) % 24.0
        # Build a fine integration over the requested window.
        n = max(2, int(dt_hr / (self.t_grid_hr[1] - self.t_grid_hr[0])) + 1)
        tt = (t0_hr + np.linspace(0.0, dt_hr, n)) % 24.0
        vals = np.interp(tt, self.t_grid_hr, self.lambda_t, period=24.0)
        return float(np.trapz(vals, dx=dt_hr / (n - 1)))

    def min_temporal_mass(self, dt_min: float) -> float:
        """Eq. (16): the lightest-traffic window of duration dt over a day."""
        return min(
            self.temporal_mass(t0, dt_min) for t0 in np.arange(0.0, 24.0, 0.25)
        )


def _fit_spatial(df: pd.DataFrame, n_days: int):
    """Fixed-bandwidth Gaussian KDE of AIS contacts on an ENU grid.

    Implemented as histogram + Gaussian smoothing, which is equivalent to a
    fixed-bandwidth Gaussian KDE evaluated on the grid but far cheaper than the
    O(points x cells) direct sum. The result is scaled to a density whose
    integral over the AO equals the average number of daily ship contacts.
    """
    # Project all contacts onto the local tangent plane (km).
    x, y = lonlat_to_xy(df.LON.values, df.LAT.values)

    # KDE grid is finer than the candidate grid so the bandwidth and the
    # discrete Laplacian (Eq. 9) are well resolved.
    cell_km = PARAMS.grid_spacing_nm * NM_TO_KM * 0.5
    cell_km = min(cell_km, 0.4)

    # Grid covering the AO bounding box.
    x_lo, y_lo = lonlat_to_xy(AO.lon_min, AO.lat_min)
    x_hi, y_hi = lonlat_to_xy(AO.lon_max, AO.lat_max)
    xs = np.arange(float(x_lo), float(x_hi) + cell_km, cell_km)
    ys = np.arange(float(y_lo), float(y_hi) + cell_km, cell_km)

    # 2-D histogram of contacts: counts per cell. Bin edges are the cell
    # centres shifted by half a cell so xs/ys sit at bin centres.
    counts, _, _ = np.histogram2d(
        y, x, bins=[np.append(ys, ys[-1] + cell_km) - cell_km / 2,
                    np.append(xs, xs[-1] + cell_km) - cell_km / 2]
    )

    # Per-day average, then smooth with a Gaussian of the requested bandwidth.
    per_day = counts / max(n_days, 1)
    sigma_px = PARAMS.spatial_bandwidth_km / cell_km
    sigma_px = max(sigma_px, 0.8)  # keep the kernel from collapsing to a spike
    smoothed = gaussian_filter(per_day, sigma=sigma_px, mode="constant")

    # Convert smoothed per-day counts to a density [contacts/day/km^2].
    lambda_s = smoothed / (cell_km ** 2)
    return xs, ys, lambda_s, cell_km


def _fit_temporal(df: pd.DataFrame):
    """von Mises KDE of contact times-of-day, normalised over 24 h.

    A day is periodic, so we map each contact's time-of-day onto a circle
    (theta in [0, 2pi)) and place a von Mises kernel on it. The von Mises
    distribution is the circular analogue of the Gaussian; its concentration
    kappa plays the role of 1/variance (kappa=36 ~ a 10-min bandwidth).
    """
    dt = pd.to_datetime(df.BaseDateTime)
    # Fractional hour-of-day of each contact, then mapped to a circle angle.
    hours = dt.dt.hour + dt.dt.minute / 60.0 + dt.dt.second / 3600.0
    theta = hours.values * (2.0 * np.pi / 24.0)        # map day -> circle

    # Evaluate the density on a regular grid of times-of-day (every 5 min).
    t_grid = np.linspace(0.0, 24.0, 24 * 12, endpoint=False)
    phi = t_grid * (2.0 * np.pi / 24.0)                # grid angles
    kappa = PARAMS.temporal_kappa
    norm = 2.0 * np.pi * i0(kappa)                     # von Mises normaliser

    # KDE = average of von Mises kernels centred at each observation. The outer
    # difference phi - theta is summed in chunks to bound peak memory use.
    dens = np.zeros_like(phi)
    chunk = 200_000
    for i in range(0, len(theta), chunk):
        d = phi[:, None] - theta[None, i:i + chunk]    # (grid, batch) angle diff
        dens += np.exp(kappa * np.cos(d)).sum(axis=1) / norm
    dens /= max(len(theta), 1)                         # mean over observations

    # Convert the angular density to a per-hour density and renormalise so it
    # integrates to 1 over a day (lambda_t is a temporal probability density;
    # the absolute traffic level lives entirely in lambda_s).
    lambda_t = dens * (2.0 * np.pi / 24.0)
    lambda_t /= np.trapz(np.append(lambda_t, lambda_t[0]),
                         dx=t_grid[1] - t_grid[0])
    return t_grid, lambda_t


def fit_model(df: pd.DataFrame) -> SpatioTemporalModel:
    """Fit the separable spatio-temporal intensity from filtered AIS rows."""
    df = df.dropna(subset=["LAT", "LON", "BaseDateTime"]).copy()
    df["_dt"] = pd.to_datetime(df.BaseDateTime)
    n_days = int(df["_dt"].dt.normalize().nunique()) or 1

    # Thin each vessel's track to one contact per dwell interval (Section 3.3:
    # a "contact" reflects vessel presence; sub-bandwidth AIS pings are
    # redundant and would otherwise over-count loitering vessels).
    dwell = PARAMS.contact_dwell_min
    if dwell and dwell > 0 and "MMSI" in df.columns:
        df["_bin"] = df["_dt"].dt.floor(f"{int(dwell)}min")
        df = df.drop_duplicates(subset=["MMSI", "_bin"])

    xs, ys, lambda_s, cell_km = _fit_spatial(df, n_days)
    t_grid, lambda_t = _fit_temporal(df)

    return SpatioTemporalModel(
        xs=xs, ys=ys, lambda_s=lambda_s, cell_km=cell_km,
        t_grid_hr=t_grid, lambda_t=lambda_t, n_days=n_days,
    )


def laplacian_field(model: SpatioTemporalModel) -> np.ndarray:
    """Discrete Laplacian of lambda_s (for Theorem 1 / Eq. 9 test)."""
    return laplace(model.lambda_s, mode="constant") / (model.cell_km ** 2)
