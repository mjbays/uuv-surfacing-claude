"""Central configuration for the UUV surfacing planner.

All parameters follow Jimenez et al. (2025), "Optimal UUV surfacing in
uncertain environments with spatio-temporal maritime traffic", Ocean
Engineering 341 (2025) 122464 -- in particular Table 1 and the Southern
California case study (Section 6.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Unit conversions
# --------------------------------------------------------------------------
NM_TO_KM = 1.852          # 1 nautical mile in kilometres
KM_TO_NM = 1.0 / NM_TO_KM
KNOT_TO_KMH = 1.852       # 1 knot == 1 NM/h == 1.852 km/h


# --------------------------------------------------------------------------
# Area of operation: Southern California (LA <-> Catalina Island)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AreaOfOperation:
    """Geographic bounding box and mission endpoints (decimal degrees)."""

    name: str = "Southern California"
    # Bounding box used to filter AIS data and build the intensity grid.
    lat_min: float = 33.20
    lat_max: float = 33.80
    lon_min: float = -118.70
    lon_max: float = -117.70

    # Mission endpoints from Section 6.3 of the paper.
    ingress_lat: float = 33.3137
    ingress_lon: float = -117.9966
    goal_lat: float = 33.6593
    goal_lon: float = -118.3153

    @property
    def lat0(self) -> float:
        """Reference latitude for the local tangent (ENU) projection."""
        return 0.5 * (self.lat_min + self.lat_max)

    @property
    def lon0(self) -> float:
        return 0.5 * (self.lon_min + self.lon_max)


# --------------------------------------------------------------------------
# Planner parameters (Table 1)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PlannerParams:
    # Neighbourhood radius r: minimum safe distance to vessels [NM].
    neighborhood_radius_nm: float = 0.5
    # Void-probability threshold epsilon: minimum acceptable surfacing safety.
    safety_threshold: float = 0.97
    # Navigation CEP percentage phi: INS error growth as a % of distance.
    cep_percent: float = 10.0
    # Expected surface duration Delta-t [minutes].
    surface_time_min: float = 5.0
    # Admissible average leg-speeds W [knots] (1-3 kt, 0.5 kt increments).
    admissible_speeds_kt: tuple = (1.0, 1.5, 2.0, 2.5, 3.0)

    # Spatial KDE bandwidth [km] (paper uses 100 m).
    spatial_bandwidth_km: float = 0.10
    # von Mises concentration kappa for the daily temporal kernel (~10 min).
    temporal_kappa: float = 36.0
    # Track thinning: keep at most one "contact" per vessel per this many
    # minutes. AIS reports far below the temporal bandwidth are redundant;
    # ~15 min reproduces the paper's order of magnitude (~23k contacts/day).
    contact_dwell_min: float = 15.0

    # Candidate-location grid spacing [NM] (~1 statute mile).
    grid_spacing_nm: float = 2 #0.869
    # Corridor half-width [NM] around the ingress->goal line within which
    # candidate locations are kept. Tractability device (not part of the
    # paper's algorithm) -- widen to search more of the AO, narrow to speed up.
    corridor_buffer_nm: float = 12.0
    # Cap on the number of candidate nodes (sub-sampled if the corridor yields
    # more), bounding the cost of the exhaustive scheduling search.
    max_candidates: int = 90
    # Time discretisation [minutes].
    time_step_min: float = 1.0
    # Maximum mission duration [hours].
    max_mission_hours: float = 24.0

    # CEP -> Gaussian sigma scale factor (Bar-Shalom et al., 2001).
    cep_to_sigma: float = 0.849

    # Traffic-aversion weight (a documented deviation from the paper's Eq. 18
    # cost). The edge cost is multiplied by (1 + alpha * m), where m is the
    # undiffused mean contact count in the surfacing neighbourhood [contacts/
    # day]. At low traffic densities the void-probability term 1/nu saturates
    # near 1 and barely distinguishes spots, so distance dominates and the
    # planner is indifferent to absolute traffic; this term restores a strong
    # preference for genuinely empty water. Set to 0 to recover the paper's
    # cost exactly. Larger values prefer emptier spots at the expense of
    # longer detours.
    traffic_aversion_per_contact: float = 1.0

    # Empty-water override (a documented deviation from the paper): a cell that
    # FAILS the Eq. 9 valley test may still be admitted as a candidate if its
    # neighbourhood is genuinely empty -- i.e. the *undiffused* mean number of
    # contacts in the disk is below this floor [contacts/day]. This rescues
    # truly open water (mass ~ 0) without re-admitting thin shipping lanes
    # (whose local peaks fail Eq. 9 for a reason). Set to 0 to disable the
    # override entirely and recover strict paper-faithful candidacy.
    empty_water_max_mass_per_day: float = 0.5

    @property
    def sigma_per_nm(self) -> float:
        """Position-error std-dev growth [NM of sigma per NM travelled]."""
        return self.cep_to_sigma * (self.cep_percent / 100.0)


@dataclass(frozen=True)
class Scenario:
    """A single planning scenario (one of the four in Section 6.3)."""

    label: str
    speeds_kt: tuple
    ingress_time_hr: float = 17.0          # 1700 hrs fixed ingress
    toa_window_hr: tuple | None = None     # (start, end) time-of-arrival, or None


DEFAULT_SCENARIOS = [
    Scenario("a_fixed_2kt", (2.0,), toa_window_hr=None),
    Scenario("b_variable", (1.0, 1.5, 2.0, 2.5, 3.0), toa_window_hr=None),
    Scenario("c_toa_0400_0500", (1.0, 1.5, 2.0, 2.5, 3.0), toa_window_hr=(4.0, 5.0)),
    Scenario("d_toa_1100_1200", (1.0, 1.5, 2.0, 2.5, 3.0), toa_window_hr=(11.0, 12.0)),
]


@dataclass(frozen=True)
class Paths:
    data_dir: str = "data"
    output_dir: str = "output"
    ais_csv: str = "data/ais_socal.csv"


AO = AreaOfOperation()
PARAMS = PlannerParams()
PATHS = Paths()
