"""The warning chain's arithmetic: pick ages, locate time and the blind radius they imply."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.latency import stages  # noqa: E402

checks = 0


def check(condition, message):
    global checks
    checks += 1
    assert condition, message


origin = 1_700_000_000_000
# first P at origin + 4 s (a station 24 km away), cluster 3 s later, solution 2 s after that
chain = stages(origin + 4_000, origin + 7_000, origin + 9_000, origin)
check(chain["pick_to_cluster_ms"] == 3_000, f"pick to cluster: {chain}")
check(chain["cluster_to_solution_ms"] == 2_000, f"cluster to solution: {chain}")
check(chain["origin_to_solution_ms"] == 9_000, f"origin to solution: {chain}")
check(chain["blind_radius_km"] == 31.9, f"9 s * 3.55 km/s = 31.9 km: {chain}")

# the same chain with a 25 s E3WS-style first fix
chain = stages(origin + 4_000, origin + 5_000, origin + 7_500, origin)
check(chain["origin_to_solution_ms"] == 7_500 and chain["blind_radius_km"] == 26.6,
      f"a 7.5 s first fix is a ~27 km blind radius: {chain}")

# a solution before its own origin (clock noise): never a negative radius
chain = stages(origin + 4_000, origin + 5_000, origin - 500, origin)
check(chain["origin_to_solution_ms"] == 0 and chain["blind_radius_km"] == 0.0,
      f"a negative age is clamped: {chain}")

print(f"latency stages: {checks} checks passed")
