"""Variable scheduling of UUV surfacing (Section 5 of Jimenez et al. 2025).

Two steps:
  1. Identify candidate surfacing locations on a regular grid (Section 5.1).
  2. Build a time-indexed multi-layer graph and find the path minimising

         (|P| - 1) * sum_i  d(p_i, p_{i+1}) / nu_tilde(N(p_{i+1}), tau_{i+1})

     subject to reachability and the uncertainty-induced safety bound
     nu_tilde > epsilon on every edge (Eqs. 17-19).

Edges respect admissible leg-speeds W and an optional time-of-arrival
window. Because surfacing time t strictly increases along any path, the
time-expanded graph is a DAG; we solve it exactly with a topological DP
that keeps the Pareto front of (number-of-legs, summed-cost) labels per
node, then minimises the product objective at the goal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import AO, PARAMS, NM_TO_KM, KNOT_TO_KMH
from model import SpatioTemporalModel, lonlat_to_xy
from safety import SafetyEvaluator


@dataclass
class Candidate:
    """A potential surfacing location (a node in the planning graph).

    Holds both the grid indices used to query the intensity/safety fields and
    the metric / geographic coordinates used for distance and plotting.
    """

    idx: int        # unique node id within a single plan() call
    ix: int         # column index into the model grid (East)
    iy: int         # row index into the model grid (North)
    x_km: float     # East coordinate on the local tangent plane [km]
    y_km: float     # North coordinate on the local tangent plane [km]
    lon: float      # longitude [deg]
    lat: float      # latitude [deg]


@dataclass
class PlanResult:
    """Outcome of planning one scenario: the chosen surfacing schedule + stats."""

    scenario: str               # scenario label (see config.Scenario)
    success: bool               # whether a feasible safe path was found
    surfacings: list            # ordered [(lon, lat, time_hr), ...] incl. endpoints
    n_surfacings: int           # intermediate surfacings (excludes ingress & goal)
    total_distance_nm: float    # summed leg distance [NM]
    objective: float            # value of Eq. (19): (|P|-1) * sum(cost)
    leg_speeds_kt: list         # chosen average speed per leg [kt]
    message: str = ""


def _dist_nm(a: Candidate, b: Candidate) -> float:
    """Euclidean distance between two nodes on the tangent plane, in NM."""
    return np.hypot(a.x_km - b.x_km, a.y_km - b.y_km) / NM_TO_KM


class SurfacingPlanner:
    """Implements the two-step planner of Section 5.

    Parameters
    ----------
    model, safety : the fitted intensity model and its safety evaluator.
    corridor_buffer_nm : half-width of the corridor (around the ingress->goal
        line) within which candidate locations are kept. Purely a tractability
        device; widen it to search more of the AO. Defaults to
        ``config.PARAMS.corridor_buffer_nm`` when not given.
    max_candidates : cap on the number of candidate nodes (sub-sampled if the
        corridor yields more), bounding the cost of the exhaustive search.
        Defaults to ``config.PARAMS.max_candidates`` when not given.
    """

    def __init__(self, model: SpatioTemporalModel, safety: SafetyEvaluator,
                 corridor_buffer_nm: float | None = None,
                 max_candidates: int | None = None):
        self.model = model
        self.safety = safety
        # Fall back to the configured values unless overridden at the call site.
        self.corridor_buffer_nm = (PARAMS.corridor_buffer_nm
                                   if corridor_buffer_nm is None
                                   else corridor_buffer_nm)
        self.max_candidates = (PARAMS.max_candidates
                               if max_candidates is None else max_candidates)

    # ---- Step 1: candidate surfacing locations ---------------------------
    def candidate_locations(self) -> list[Candidate]:
        """Sample a regular grid and keep cells that pass the candidacy test.

        A cell is a candidate (Section 5.1) if it satisfies Eq. (9) and has
        void probability above epsilon at the lightest-traffic window tau_hat.
        Both checks are delegated to ``SafetyEvaluator.is_candidate``.
        """
        # Candidate grid spacing (~1 statute mile per the paper), in km.
        spacing_km = PARAMS.grid_spacing_nm * NM_TO_KM
        # AO bounding box corners on the tangent plane.
        x_lo, y_lo = lonlat_to_xy(AO.lon_min, AO.lat_min)
        x_hi, y_hi = lonlat_to_xy(AO.lon_max, AO.lat_max)

        # Endpoints define the corridor used to prune far-away candidates.
        ing = self._endpoint(AO.ingress_lon, AO.ingress_lat)
        goal = self._endpoint(AO.goal_lon, AO.goal_lat)
        buf_km = self.corridor_buffer_nm * NM_TO_KM

        cands: list[Candidate] = []
        idx = 0
        gx = np.arange(float(x_lo), float(x_hi), spacing_km)
        gy = np.arange(float(y_lo), float(y_hi), spacing_km)
        for yk in gy:
            for xk in gx:
                # Restrict to a corridor around the ingress->goal line to keep
                # the exhaustive search tractable (a practical, not algorithmic,
                # pruning -- widen corridor_buffer_nm to search the full AO).
                if self._dist_to_segment(xk, yk, ing, goal) > buf_km:
                    continue
                ix, iy = self.safety.nearest_index(xk, yk)
                if self.safety.is_candidate(ix, iy):
                    cands.append(Candidate(idx, ix, iy, xk, yk,
                                           *self._xy_lonlat(xk, yk)))
                    idx += 1
        # Always include the goal as a terminal candidate (Section 5.1).
        cands = self._subsample(cands)
        return cands

    # ---- Step 2: time-indexed graph + DP ---------------------------------
    def plan(self, scenario) -> PlanResult:
        """Find the optimal surfacing schedule for one scenario (Eq. 19).

        Builds the time-expanded graph implicitly (edges generated on the fly)
        and solves it with a topological dynamic program over surfacing time.
        """
        # Build the node set: candidate cells plus the two fixed endpoints.
        cands = self.candidate_locations()
        ingress = self._make_endpoint(AO.ingress_lon, AO.ingress_lat, len(cands))
        goal = self._make_endpoint(AO.goal_lon, AO.goal_lat, len(cands) + 1)

        nodes = cands + [ingress, goal]
        start_t = scenario.ingress_time_hr          # fixed ingress time [h]
        speeds = scenario.speeds_kt                 # admissible leg speeds [kt]
        eps = PARAMS.safety_threshold               # safety bound epsilon
        dt_surf_hr = PARAMS.surface_time_min / 60.0  # surface dwell [h]

        # Time-expanded states keyed by (node_idx, minute). Surfacing time is
        # discretised to 1-min increments (Section 5.2.1), which collapses the
        # otherwise-exponential set of continuous-time paths into a DAG. Each
        # state holds the Pareto front of (n_legs, summed_cost) labels. States
        # are popped in increasing time order and expanded exactly once: since
        # every edge strictly increases time, all incoming edges of a state are
        # processed before it is popped, so its labels are final at pop time.
        from heapq import heappush, heappop

        step_hr = PARAMS.time_step_min / 60.0        # graph layer spacing [h]

        def snap(t_hr: float) -> tuple[int, float]:
            """Snap a continuous time to the nearest discrete minute layer.

            Returns both the integer minute (used as the state key) and the
            corresponding time in hours (stored for reconstruction/reporting).
            """
            minute = int(round(t_hr / step_hr))
            return minute, minute * step_hr

        # Seed the DP at the ingress node/time with a zero-cost, zero-leg label.
        m0, t0 = snap(start_t)
        start_state = (ingress.idx, m0)
        # A label is a tuple: (n_legs, sum_cost, parent_state, leg_speed, t_hr).
        labels: dict[tuple, list] = {start_state: [(0, 0.0, None, None, t0)]}
        pq = [(m0, start_state)]      # min-heap ordered by minute (time order)
        expanded: set = set()         # states already expanded (finalised)
        best_goal = None              # (objective, goal_state) seen so far
        targets = cands + [goal]      # nodes an edge may lead to (not ingress)
        # Precompute each node's distance to the goal for forward-progress
        # pruning: an edge may only move the UUV strictly closer to the goal.
        # This keeps the search tractable; drop it to allow detours/loitering.
        dgoal = {n.idx: _dist_nm(n, goal) for n in nodes}

        # Topological DP: pop states in increasing time. Because every edge
        # strictly increases time, a state's incoming edges are all processed
        # before it is popped, so its label set is final at pop time.
        while pq:
            _, state = heappop(pq)
            if state in expanded:
                continue              # stale heap entry; already finalised
            expanded.add(state)
            node_idx, _ = state
            if node_idx == goal.idx:
                continue              # goal is terminal; never expand outward
            cur_node = nodes[node_idx]
            t_cur = labels[state][0][4]   # current surfacing time [h]
            # Generate edges to every reachable successor at every leg speed.
            for tgt in targets:
                if tgt.idx == node_idx:
                    continue
                if tgt.idx != goal.idx and dgoal[tgt.idx] >= dgoal[node_idx]:
                    continue  # forward-progress pruning
                d_nm = _dist_nm(cur_node, tgt)
                if d_nm <= 1e-6:
                    continue
                for w in speeds:
                    # Arrival time = current time + surface dwell + transit (Eq.17).
                    travel_hr = d_nm / (w * KNOT_TO_KMH / NM_TO_KM)
                    minute, t_next = snap(t_cur + dt_surf_hr + travel_hr)
                    # Enforce the maximum mission duration.
                    if (t_next - start_t) > PARAMS.max_mission_hours:
                        continue
                    # Uncertainty-induced safety on this edge (Eq. 18 condition):
                    # CEP grows with this leg's distance d_nm since the last fix.
                    nu = self.safety.void_probability(
                        tgt.ix, tgt.iy, t_next % 24.0, dist_nm=d_nm)
                    if nu <= eps:
                        continue      # edge violates the safety bound -> skip
                    # Time-of-arrival window applies only at the goal node.
                    if tgt.idx == goal.idx and scenario.toa_window_hr is not None:
                        lo, hi = scenario.toa_window_hr
                        if not (lo <= (t_next % 24.0) <= hi):
                            continue
                    # Edge weight: uncertainty-conditioned distance (Eq. 18),
                    # times a traffic-aversion factor (1 + alpha * m) on the
                    # surfacing point's absolute neighbourhood traffic m. At low
                    # densities 1/nu saturates near 1, so without this term the
                    # cost is dominated by distance and the planner ignores
                    # emptier spots slightly off the direct line. alpha=0
                    # recovers the paper's exact cost. The goal node is exempt
                    # (it is a fixed endpoint, not a surfacing choice).
                    cost = d_nm / nu
                    alpha = PARAMS.traffic_aversion_per_contact
                    if alpha and tgt.idx != goal.idx:
                        m = self.safety.spatial_mass(tgt.ix, tgt.iy, 0.0)
                        cost *= (1.0 + alpha * m)
                    nxt_state = (tgt.idx, minute)
                    # Relax every Pareto label of the current state onto nxt_state.
                    for (legs, scost, _, _, _) in labels[state]:
                        nl, ns = legs + 1, scost + cost
                        # Skip if an existing label already dominates this one.
                        if self._dominated(labels.get(nxt_state), nl, ns):
                            continue
                        labels.setdefault(nxt_state, [])
                        labels[nxt_state] = self._insert_label(
                            labels[nxt_state], (nl, ns, state, w, t_next))
                        if tgt.idx == goal.idx:
                            # Evaluate the product objective (Eq. 19) at the goal.
                            obj = nl * ns
                            if best_goal is None or obj < best_goal[0]:
                                best_goal = (obj, nxt_state)
                        elif nxt_state not in expanded:
                            heappush(pq, (minute, nxt_state))

        if best_goal is None:
            return PlanResult(scenario.label, False, [], 0, 0.0, float("inf"),
                              [], message="No feasible safe path found.")
        return self._reconstruct(best_goal, labels, nodes, scenario)

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _dominated(existing, legs, scost) -> bool:
        """True if some existing label is no worse in BOTH legs and cost.

        We minimise the product legs*cost, so we cannot discard a label that
        trades fewer legs for higher cost (or vice versa). Only a label that is
        dominated in both objectives is provably useless.
        """
        if not existing:
            return False
        return any(lab[0] <= legs and lab[1] <= scost for lab in existing)

    @staticmethod
    def _insert_label(front, new):
        """Add ``new`` to a state's Pareto front, dropping labels it dominates."""
        nl, ns = new[0], new[1]
        front = [lab for lab in front if not (lab[0] >= nl and lab[1] >= ns)]
        front.append(new)
        return front

    def _reconstruct(self, best_goal, labels, nodes, scenario) -> PlanResult:
        """Walk parent pointers back from the goal to recover the schedule."""
        obj, state = best_goal
        chain = []
        # At the goal, the winning label is the one with minimal product.
        front = labels[state]
        lab = min(front, key=lambda l: l[0] * l[1])
        cur_state, cur_lab = state, lab
        # Follow parent_state pointers until we reach the ingress (no parent).
        while cur_lab[2] is not None:
            node_idx, _ = cur_state
            chain.append((nodes[node_idx], cur_lab[4], cur_lab[3]))
            parent_state = cur_lab[2]
            # Among the parent's labels, pick the one with (legs-1) that most
            # plausibly produced cur_lab (labels store parent state, not the
            # exact parent label, so we match on leg count then product).
            target_legs = cur_lab[0] - 1
            p_front = labels[parent_state]
            cur_lab = min(p_front, key=lambda l: (abs(l[0] - target_legs),
                                                  l[0] * l[1]))
            cur_state = parent_state
        # Prepend the ingress node and put the chain in forward order.
        node_idx, _ = cur_state
        chain.append((nodes[node_idx], cur_lab[4], None))
        chain.reverse()

        surfacings = [(n.lon, n.lat, round(t % 24.0, 3)) for (n, t, _) in chain]
        speeds = [w for (_, _, w) in chain if w is not None]
        total_d = sum(_dist_nm(chain[i][0], chain[i + 1][0])
                      for i in range(len(chain) - 1))
        return PlanResult(
            scenario.label, True, surfacings,
            n_surfacings=len(chain) - 2,   # exclude ingress and goal
            total_distance_nm=total_d, objective=obj,
            leg_speeds_kt=speeds,
            message=f"Path with {len(chain) - 1} legs, objective={obj:.2f}",
        )

    # ---- geometry utilities ----------------------------------------------
    def _endpoint(self, lon, lat):
        """Project a lon/lat endpoint to (x, y) km on the tangent plane."""
        x, y = lonlat_to_xy(lon, lat)
        return float(x), float(y)

    def _make_endpoint(self, lon, lat, idx) -> Candidate:
        """Build a Candidate node for a fixed endpoint (ingress or goal)."""
        x, y = self._endpoint(lon, lat)
        ix, iy = self.safety.nearest_index(x, y)
        return Candidate(idx, ix, iy, x, y, lon, lat)

    def _xy_lonlat(self, xk, yk):
        """Inverse projection: tangent-plane (km) back to lon/lat (deg)."""
        from model import xy_to_lonlat
        lon, lat = xy_to_lonlat(xk, yk)
        return float(lon), float(lat)

    @staticmethod
    def _dist_to_segment(px, py, a, b) -> float:
        """Shortest distance from point (px, py) to the segment a--b.

        Used by the corridor filter. Projects the point onto the segment,
        clamps the projection parameter to [0, 1], and returns the gap.
        """
        ax, ay = a
        bx, by = b
        abx, aby = bx - ax, by - ay
        denom = abx * abx + aby * aby
        # Projection parameter t of the point onto the infinite line a--b.
        t = 0.0 if denom == 0 else ((px - ax) * abx + (py - ay) * aby) / denom
        t = max(0.0, min(1.0, t))                 # clamp to the segment
        cx, cy = ax + t * abx, ay + t * aby       # closest point on segment
        return np.hypot(px - cx, py - cy)

    def _subsample(self, cands):
        """Cap the candidate count and renumber idx to be contiguous.

        If the corridor produced more than ``max_candidates`` cells, keep an
        evenly spaced subset so the exhaustive search stays affordable.
        """
        if len(cands) <= self.max_candidates:
            return [Candidate(i, *c_fields(c)) for i, c in enumerate(cands)]
        step = len(cands) / self.max_candidates
        picked = [cands[int(i * step)] for i in range(self.max_candidates)]
        return [Candidate(i, *c_fields(c)) for i, c in enumerate(picked)]


def c_fields(c: Candidate):
    """Return a Candidate's fields (minus idx) for cheap re-numbering."""
    return (c.ix, c.iy, c.x_km, c.y_km, c.lon, c.lat)
