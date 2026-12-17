"""The warning chain in numbers, one log line per new local earthquake.

The stages, in the order they happen:

    first P at a station ──pick──▶ cluster created ──locate──▶ solution ──wire──▶ client
    |<-- pick_to_cluster_ms -->|<-- cluster_to_solution_ms -->| (measured by tools/measure_latency.py)

The number that matters for the blind zone is ``origin_to_solution_ms``: the estimated
origin of the quake against the moment its solution exists. With Vs = 3.55 km/s the ground
within that many kilometres of the epicenter feels the S wave before the alert does.
"""
from __future__ import annotations

VS_KM_S = 3.55


def stages(first_pick_ms: int, cluster_ms: int, solution_ms: int, origin_ms: int,
           vs_km_s: float = VS_KM_S) -> dict:
    """The chain's durations (ms) and the blind radius (km) at the moment of the solution."""
    origin_to_solution = max(0, int(solution_ms) - int(origin_ms))
    return {
        "pick_to_cluster_ms": max(0, int(cluster_ms) - int(first_pick_ms)),
        "cluster_to_solution_ms": max(0, int(solution_ms) - int(cluster_ms)),
        "origin_to_solution_ms": origin_to_solution,
        "blind_radius_km": round(origin_to_solution / 1000.0 * vs_km_s, 1),
    }
