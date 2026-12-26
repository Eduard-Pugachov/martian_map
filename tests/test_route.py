import numpy as np
import pytest

from martianmap.terrain import route as route_mod
from martianmap.terrain.route import least_cost_route, path_stats, resolve_backend, straight_line

HAVE_CPP = route_mod._cpp is not None
# every routing test runs on both routers; "cpp" is skipped (not failed) when the extension isn't built
BACKENDS = ["skimage", pytest.param("cpp", marks=pytest.mark.skipif(not HAVE_CPP, reason="C++ extension not built"))]


def wall_with_gap() -> np.ndarray:
    cost = np.ones((7, 7))
    cost[:, 3] = np.inf
    cost[6, 3] = 1.0  # only way through is the bottom row
    return cost


@pytest.mark.parametrize("backend", BACKENDS)
def test_route_goes_through_gap_and_avoids_walls(backend: str) -> None:
    cost = wall_with_gap()
    path = least_cost_route(cost, (0, 0), (0, 6), backend=backend)
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (0, 6)
    assert np.isfinite(cost[path[:, 0], path[:, 1]]).all()
    assert (6, 3) in map(tuple, path)


@pytest.mark.parametrize("backend", BACKENDS)
def test_route_prefers_cheap_detour(backend: str) -> None:
    cost = np.ones((5, 9))
    cost[0:3, 4] = 50.0  # expensive band, cheap gap at the bottom
    path = least_cost_route(cost, (0, 0), (0, 8), backend=backend)
    assert cost[path[:, 0], path[:, 1]].max() == 1.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_unreachable_or_blocked_endpoints_raise(backend: str) -> None:
    cost = np.ones((3, 3))
    cost[:, 1] = np.inf
    with pytest.raises(ValueError):
        least_cost_route(cost, (0, 0), (0, 2), backend=backend)
    with pytest.raises(ValueError, match="goal"):
        least_cost_route(np.ones((3, 3)) + np.diag([0, 0, np.inf]), (0, 0), (2, 2), backend=backend)


def error_message(fn) -> str:
    with pytest.raises(ValueError) as e:
        fn()
    return str(e.value)


@pytest.mark.skipif(not HAVE_CPP, reason="C++ extension not built")
def test_both_backends_raise_the_same_messages() -> None:
    """The app shows these messages to the user, so switching router must not change them."""
    walled = np.ones((3, 3))
    walled[:, 1] = np.inf
    cases = [
        (walled, (0, 0), (0, 2)),                                # unreachable
        (np.ones((3, 3)) + np.diag([np.inf, 0, 0]), (0, 0), (2, 2)),  # blocked start
        (np.ones((3, 3)) + np.diag([0, 0, -2.0]), (0, 0), (2, 2)),    # negative goal = impassable
        (np.ones((3, 3)), (0, 0), (3, 0)),                       # outside the map
        (np.ones((3, 3)), (-1, 0), (2, 2)),                      # negative index: outside, not wrapped
    ]
    for cost, s, g in cases:
        msgs = {b: error_message(lambda b=b: least_cost_route(cost, s, g, backend=b)) for b in ("skimage", "cpp")}
        assert msgs["skimage"] == msgs["cpp"], (s, g, msgs)


@pytest.mark.parametrize("backend", BACKENDS)
def test_nan_cells_are_impassable_not_a_crash(backend: str) -> None:
    cost = np.ones((4, 4))
    cost[:3, 2] = np.nan  # without the guard this segfaults skimage
    path = least_cost_route(cost, (0, 0), (0, 3), backend=backend)
    assert np.isfinite(cost[path[:, 0], path[:, 1]]).all() and (3, 2) in map(tuple, path)
    cost[3, 2] = np.nan
    with pytest.raises(ValueError):
        least_cost_route(cost, (0, 0), (0, 3), backend=backend)


@pytest.mark.skipif(not HAVE_CPP, reason="C++ extension not built")
@pytest.mark.parametrize("seed", range(10))
def test_backends_agree_on_optimal_cost(seed: int) -> None:
    rng = np.random.default_rng(seed)
    cost = np.where(rng.random((80, 80)) < 0.15, np.inf, 1 + 9 * rng.random((80, 80)))
    cost[0, 0] = cost[79, 79] = 1.0

    def total(path: np.ndarray) -> float:
        c = cost[path[:, 0], path[:, 1]]
        return float(np.sum((c[:-1] + c[1:]) / 2 * np.hypot(*np.diff(path, axis=0).T)))

    try:
        sk = total(least_cost_route(cost, (0, 0), (79, 79), backend="skimage"))
    except ValueError:
        with pytest.raises(ValueError):
            least_cost_route(cost, (0, 0), (79, 79), backend="cpp")
        return
    assert total(least_cost_route(cost, (0, 0), (79, 79), backend="cpp")) == pytest.approx(sk, rel=1e-9)


def test_resolve_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_backend("skimage") == "skimage"
    with pytest.raises(ValueError, match="backend"):
        resolve_backend("dijkstra")
    if HAVE_CPP:
        assert resolve_backend("auto") == resolve_backend("cpp") == "cpp"
    monkeypatch.setattr(route_mod, "_cpp", None)  # as if the extension were never built
    assert resolve_backend("auto") == "skimage"
    with pytest.raises(ImportError, match="uv pip install ./cpp"):
        resolve_backend("cpp")


def test_auto_falls_back_to_skimage_and_still_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(route_mod, "_cpp", None)
    path = least_cost_route(wall_with_gap(), (0, 0), (0, 6), backend="auto")
    assert (6, 3) in map(tuple, path)


def test_default_backend_comes_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    route_mod.default_backend.cache_clear()
    monkeypatch.setattr(route_mod, "load_config", lambda: {"route": {"backend": "skimage"}})
    assert route_mod.default_backend() == "skimage"
    route_mod.default_backend.cache_clear()
    monkeypatch.setattr(route_mod, "load_config", lambda: {"route": {}})  # key missing -> auto
    assert route_mod.default_backend() == ("cpp" if HAVE_CPP else "skimage")
    route_mod.default_backend.cache_clear()


def test_straight_line_endpoints() -> None:
    p = straight_line((0, 0), (3, 6))
    assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (3, 6) and len(p) == 7


def test_path_stats() -> None:
    path = np.array([[0, 0], [1, 1], [1, 2]])
    slope = np.array([[5.0, 0, 0], [0, 12.0, 30.0]])
    dem = np.array([[100.0, 0, 0], [0, 103.0, 101.0]])
    cost = np.array([[1.0, 1, 1], [1, 2.0, np.inf]])
    s = path_stats(path, slope, dem, cost, cell_m=5.0, caution_deg=10.0)
    assert s["length_m"] == pytest.approx(5 * (np.sqrt(2) + 1))
    assert s["climb_m"] == 3.0 and s["max_slope_deg"] == 30.0
    assert s["impassable_cells"] == 1 and s["pct_caution_or_worse"] == pytest.approx(200 / 3)
