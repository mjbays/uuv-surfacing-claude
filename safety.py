"""Surfacing safety: void probability and uncertainty-induced safety.

Implements Section 4 of Jimenez et al. (2025):

  * void probability  nu(N(p), tau) = exp(-Lambda_{N(p),tau})           (Eq. 7)
  * uncertainty diffusion  lambda_tilde = lambda_s * g_sigma            (Eq. 8)
        where sigma = 0.849 * phi * d  (CEP growth with distance d)
  * Theorem 1 / Eq. (9) candidacy test  integral of Laplacian > 0.

All spatial integrals are taken over the disk-shaped neighbourhood N(p) of
radius r centred at a surfacing location p, evaluated on the model grid.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from config import PARAMS, NM_TO_KM
from model import SpatioTemporalModel, laplacian_field


class SafetyEvaluator:
    """Answers safety/candidacy queries against a fitted intensity model.

    Several intermediate quantities are cached because the planner evaluates
    safety on a very large number of edges:
      * diffused spatial intensities, keyed by quantised sigma;
      * neighbourhood spatial integrals, keyed by (cell, sigma);
      * the per-minute temporal mass of the surface window.
    """

    def __init__(self, model: SpatioTemporalModel):
        self.model = model
        self.cell = model.cell_km                            # grid spacing [km]
        self.r_km = PARAMS.neighborhood_radius_nm * NM_TO_KM  # neighbourhood r [km]
        self._lap = laplacian_field(model)                   # Laplacian of lambda_s
        # Cache of diffused spatial intensities keyed by quantised sigma [km].
        # sigma=0 (no uncertainty) maps to the original, undiffused field.
        self._diffused: dict[float, np.ndarray] = {0.0: model.lambda_s}
        # Cache of neighbourhood spatial integrals keyed by (ix, iy, sigma_key).
        self._mass_cache: dict[tuple, float] = {}
        # Precompute the temporal mass (integral of lambda_t over the 5-min
        # surface window) for every minute of the day, so void_probability is a
        # cheap array lookup instead of an integration.
        self._tmass = np.array([
            model.temporal_mass(m / 60.0, PARAMS.surface_time_min)
            for m in range(1440)
        ])

    # ---- index helpers ----------------------------------------------------
    def _disk_mask(self, ix: int, iy: int) -> tuple[np.ndarray, np.ndarray]:
        """Return grid indices and a boolean mask for the disk N(p) at (ix, iy).

        Works on a small window of radius ``rad`` cells around the centre to
        avoid scanning the whole grid; the mask selects cells whose centres
        lie within r_km of the centre cell.
        """
        rad = int(np.ceil(self.r_km / self.cell))
        # Clip the window to the grid bounds.
        iy0, iy1 = max(0, iy - rad), min(len(self.model.ys), iy + rad + 1)
        ix0, ix1 = max(0, ix - rad), min(len(self.model.xs), ix + rad + 1)
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
        # Squared distance (km^2) of each window cell from the centre cell.
        d2 = ((xx - ix) ** 2 + (yy - iy) ** 2) * (self.cell ** 2)
        return (yy, xx), d2 <= self.r_km ** 2

    def nearest_index(self, x_km: float, y_km: float) -> tuple[int, int]:
        """Map a tangent-plane (x, y) km coordinate to the nearest grid cell."""
        ix = int(np.clip(round((x_km - self.model.xs[0]) / self.cell),
                         0, len(self.model.xs) - 1))
        iy = int(np.clip(round((y_km - self.model.ys[0]) / self.cell),
                         0, len(self.model.ys) - 1))
        return ix, iy

    # ---- uncertainty diffusion (Eq. 8) -----------------------------------
    def sigma_for_distance(self, dist_nm: float) -> float:
        """CEP-driven position-error std-dev [km] after travelling dist_nm.

        sigma = 0.849 * phi * d (PlannerParams.sigma_per_nm folds in 0.849 and
        the CEP percentage); the result is converted from NM to km.
        """
        return PARAMS.sigma_per_nm * dist_nm * NM_TO_KM

    def _diffused_field(self, sigma_km: float) -> np.ndarray:
        """Return lambda_s convolved with a Gaussian of width sigma (Eq. 8).

        Results are cached by sigma quantised to the grid spacing, since many
        leg distances map to nearly the same diffusion.
        """
        key = round(sigma_km / self.cell, 1) * self.cell  # quantise for caching
        if key not in self._diffused:
            sig_px = max(sigma_km / self.cell, 1e-3)       # sigma in pixels
            self._diffused[key] = gaussian_filter(
                self.model.lambda_s, sigma=sig_px, mode="constant"
            )
        return self._diffused[key]

    # ---- spatial integrals over N(p) -------------------------------------
    def spatial_mass(self, ix: int, iy: int, sigma_km: float = 0.0) -> float:
        """Integral of the (optionally diffused) lambda_s over the disk N(p).

        With sigma_km > 0 this is the uncertainty-conditioned mass Lambda~(N(p))
        of Eq. (8); with sigma_km = 0 it is the plain Lambda(N(p)).
        """
        skey = round(sigma_km / self.cell, 1)
        ckey = (ix, iy, skey)
        cached = self._mass_cache.get(ckey)
        if cached is not None:
            return cached
        field = self._diffused_field(sigma_km) if sigma_km > 0 else self.model.lambda_s
        (yy, xx), mask = self._disk_mask(ix, iy)
        # Sum the density over the disk and multiply by the cell area to integrate.
        val = float(field[yy, xx][mask].sum()) * (self.cell ** 2)
        self._mass_cache[ckey] = val
        return val

    def laplacian_mass(self, ix: int, iy: int) -> float:
        """Integral of the Laplacian of lambda_s over N(p) -- Eq. (9)."""
        (yy, xx), mask = self._disk_mask(ix, iy)
        return float(self._lap[yy, xx][mask].sum()) * (self.cell ** 2)

    # ---- safety (Eq. 7) ---------------------------------------------------
    def void_probability(self, ix: int, iy: int, t0_hr: float,
                         dist_nm: float = 0.0) -> float:
        """Uncertainty-induced surfacing safety nu_tilde(N(p), tau) (Eq. 7).

        Lambda~ = (spatial mass of the sigma-diffused intensity over N(p))
                  x (temporal mass of lambda_t over the surface window at t0).
        Returns exp(-Lambda~), the probability the disk is empty of vessels.
        """
        sigma = self.sigma_for_distance(dist_nm)
        lam_space = self.spatial_mass(ix, iy, sigma)
        lam_time = self._tmass[int(round(t0_hr * 60.0)) % 1440]
        return float(np.exp(-lam_space * lam_time))

    def satisfies_eq9(self, ix: int, iy: int) -> bool:
        """Theorem 1 candidacy condition (Eq. 9): Laplacian integral > 0.

        Only where this holds does diffusing the intensity (adding uncertainty)
        decrease safety, which the planner relies on; cells failing it are
        excluded from candidacy.
        """
        return self.laplacian_mass(ix, iy) > 0.0

    def is_candidate(self, ix: int, iy: int) -> bool:
        """Candidate test (Section 5.1) with an empty-water override.

        Paper-faithful rule: a cell qualifies if it satisfies Eq. (9) (it is a
        local traffic *valley*) AND has nu > epsilon at the lightest-traffic
        window tau_hat (Eq. 16).

        Override (a documented deviation from Jimenez et al.): a cell that FAILS
        Eq. (9) is still admitted if its neighbourhood is *genuinely empty* --
        the undiffused mean contact count in the disk is below a small absolute
        floor (config.empty_water_max_mass_per_day). This is essential: we must
        use the UNDIFFUSED mass, because for a non-Eq.9 cell (a local peak, e.g.
        a thin shipping lane) diffusion *spreads the peak out and lowers* the
        in-disk mass, making it look safer than it is -- exactly the optimism
        Eq. 9 / Theorem 1 guards against. Keying on absolute emptiness admits
        open water (mass ~ 0) while still rejecting lane peaks (mass >> floor).
        """
        # tau_hat is location-independent; compute once and reuse.
        if not hasattr(self, "_tau_hat"):
            self._tau_hat = self.model.min_temporal_mass(PARAMS.surface_time_min)
        tau = self._tau_hat  # tau_hat, Eq. (16)

        # Must be safe at the most permissive time, with no uncertainty.
        lam0 = self.spatial_mass(ix, iy, 0.0)
        if np.exp(-lam0 * tau) <= PARAMS.safety_threshold:
            return False

        # Paper-faithful path: local traffic valley (Eq. 9 holds).
        if self.satisfies_eq9(ix, iy):
            return True

        # Empty-water override: admit only genuinely open water, judged by the
        # UNDIFFUSED absolute neighbourhood mass (never the diffused value).
        return lam0 < PARAMS.empty_water_max_mass_per_day
