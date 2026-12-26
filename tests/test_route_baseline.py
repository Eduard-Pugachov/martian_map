"""C++ router vs the Phase 0 reference (tests/data/route_baseline.json, made with skimage by scripts/route_baseline.py).

Same optimal cost on every pair and every cost map the app routes on. Paths may differ between equal-cost routes,
so they are checked for validity, not compared cell by cell.
"""

import importlib.util
import json

import numpy as np
import pytest

from martianmap.config import load_config, repo_path
from martianmap.terrain import route as route_mod
from martianmap.terrain.route import least_cost_route

if route_mod._cpp is None:
    pytest.skip("C++ extension not built (uv pip install ./cpp)", allow_module_level=True)
if not repo_path(load_config()["app"]["bundle"]).exists():
    pytest.skip("app bundle not built (scripts/export_app_data.py)", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("route_baseline", repo_path("scripts/route_baseline.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

BASELINE = json.loads(repo_path("tests/data/route_baseline.json").read_text())
COSTS, _ = rb.app_costs(load_config())


def test_baseline_matches_the_app_maps() -> None:
    assert BASELINE["keys"] == list(COSTS) and BASELINE["grid_shape"] == list(next(iter(COSTS.values())).shape)


@pytest.mark.parametrize("i", range(len(BASELINE["pairs"])))
def test_cpp_matches_reference_cost_on_every_map(i: int) -> None:
    pair = BASELINE["pairs"][i]
    start, goal = tuple(pair["start"]), tuple(pair["goal"])
    for key, cost in COSTS.items():
        want = pair["cost"][key]
        if want is None:  # unreachable in the reference
            with pytest.raises(ValueError):
                least_cost_route(cost, start, goal, backend="cpp")
            continue
        path = least_cost_route(cost, start, goal, backend="cpp")
        assert tuple(path[0]) == start and tuple(path[-1]) == goal, key
        steps = np.abs(np.diff(path, axis=0))
        assert steps.max() <= 1 and (steps.sum(axis=1) > 0).all(), key  # 8-neighbour moves, no repeats
        assert np.isfinite(cost[path[:, 0], path[:, 1]]).all(), key
        assert rb.path_cost(cost, path) == pytest.approx(want, rel=1e-9), key
