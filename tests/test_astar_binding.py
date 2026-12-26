"""The C++ A* Python binding (module martianmap_astar, built from cpp/ with `uv pip install ./cpp`).

Skipped when the extension isn't installed: the app falls back to skimage then (wired in route.py, Phase 3).
"""

import threading

import numpy as np
import pytest
from skimage.graph import route_through_array

astar = pytest.importorskip("martianmap_astar", reason="C++ extension not built (uv pip install ./cpp)")


def path_cost(cost: np.ndarray, path: np.ndarray) -> float:
    c = cost[path[:, 0], path[:, 1]].astype(np.float64)
    return float(np.sum((c[:-1] + c[1:]) / 2 * np.hypot(*np.diff(path, axis=0).T)))


def wall_with_gap() -> np.ndarray:
    cost = np.ones((7, 7))
    cost[:, 3] = np.inf
    cost[6, 3] = 1.0
    return cost


def test_found_route_shape_types_and_cost() -> None:
    cost = wall_with_gap()
    r = astar.route(cost, (0, 0), (0, 6))
    assert r["status"] == "found"
    p = r["path"]
    assert isinstance(p, np.ndarray) and p.dtype == np.int64 and p.ndim == 2 and p.shape[1] == 2
    assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (0, 6) and (6, 3) in map(tuple, p)
    assert np.all(np.abs(np.diff(p, axis=0)) <= 1)
    assert r["cost"] == pytest.approx(path_cost(cost, p), rel=1e-12)
    assert isinstance(r["expanded"], int) and r["expanded"] > 0


def test_statuses_and_empty_path() -> None:
    cost = np.ones((3, 3))
    cost[:, 1] = np.inf
    r = astar.route(cost, (0, 0), (0, 2))
    assert r["status"] == "unreachable" and r["path"].shape == (0, 2)
    blocked = np.ones((3, 3))
    blocked[2, 2] = np.inf
    assert astar.route(blocked, (0, 0), (2, 2))["status"] == "blocked_goal"
    assert astar.route(blocked, (2, 2), (0, 0))["status"] == "blocked_start"


def test_nan_is_impassable_not_a_crash() -> None:
    cost = np.ones((3, 3))
    cost[:, 1] = np.nan  # this input segfaults skimage's route_through_array
    assert astar.route(cost, (0, 0), (0, 2))["status"] == "unreachable"


def test_start_equals_goal() -> None:
    r = astar.route(np.ones((4, 4)), (2, 1), (2, 1))
    assert r["status"] == "found" and r["path"].tolist() == [[2, 1]] and r["cost"] == 0.0


def test_dtypes_and_non_contiguous_input_give_the_same_route() -> None:
    rng = np.random.default_rng(0)
    base = 1 + 9 * rng.random((40, 60))
    ref = astar.route(base, (0, 0), (39, 59))
    f32 = astar.route(base.astype(np.float32), (0, 0), (39, 59))
    assert f32["cost"] == pytest.approx(path_cost(base.astype(np.float32), f32["path"]), rel=1e-6)
    ints = astar.route(np.rint(base).astype(np.int32), (0, 0), (39, 59))  # converted to float64
    assert ints["status"] == "found"
    wide = np.repeat(base, 2, axis=1)[:, ::2]  # a strided view, equal to base: copied to contiguous
    assert not wide.flags.c_contiguous
    assert astar.route(wide, (0, 0), (39, 59))["cost"] == ref["cost"]
    fortran = np.asfortranarray(base)
    assert astar.route(fortran, (0, 0), (39, 59))["cost"] == ref["cost"]


def test_bad_arguments_raise() -> None:
    cost = np.ones((3, 4))
    for start, goal in [((3, 0), (0, 0)), ((0, 4), (0, 0)), ((0, 0), (-1, 0)), ((0, 0), (0, -1))]:
        with pytest.raises(ValueError, match="outside"):
            astar.route(cost, start, goal)
    with pytest.raises(TypeError):
        astar.route(np.ones(5), (0, 0), (0, 1))  # 1-D
    with pytest.raises(TypeError):
        astar.route(np.ones((2, 2, 2)), (0, 0), (0, 1))  # 3-D


def test_path_outlives_inputs() -> None:
    r = astar.route(np.ones((50, 50)), (0, 0), (49, 49))
    path = r["path"]
    del r
    assert path.tolist()[-1] == [49, 49] and len(path) == 50


def test_threads_run_concurrently_and_agree() -> None:
    cost = 1 + 9 * np.random.default_rng(1).random((300, 300))
    want = astar.route(cost, (0, 0), (299, 299))["cost"]
    got = []
    threads = [threading.Thread(target=lambda: got.append(astar.route(cost, (0, 0), (299, 299))["cost"]))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [want] * 4


@pytest.mark.parametrize("seed", range(30))
def test_same_optimal_cost_as_skimage(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(2, 60, size=2)
    cost = np.where(rng.random((rows, cols)) < 0.2, np.inf, 1 + 9 * rng.random((rows, cols)))
    start, goal = (0, 0), (int(rows) - 1, int(cols) - 1)
    cost[start] = cost[goal] = 1.0
    r = astar.route(cost, start, goal)
    try:
        sk_path, _ = route_through_array(cost, start, goal, fully_connected=True, geometric=True)
    except ValueError:
        assert r["status"] == "unreachable"
        return
    assert r["status"] == "found"
    assert r["cost"] == pytest.approx(path_cost(cost, np.asarray(sk_path)), rel=1e-9)
