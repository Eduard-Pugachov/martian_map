"""Least-cost routes and path statistics.

Two interchangeable routers with the same step cost and the same optimal route cost:
  - "cpp":     the C++ A* in cpp/ (module martianmap_astar, installed with `uv pip install ./cpp`)
  - "skimage": skimage.graph.route_through_array (Dijkstra), the original router and the fallback
config.yaml `route.backend` picks one; "auto" uses C++ when it is installed, else skimage. Among equal-cost routes
the two may return different paths (the crater floor has many near-equal corridors).
"""

import logging
from functools import cache

import numpy as np
from skimage.draw import line
from skimage.graph import route_through_array

from martianmap.config import load_config

try:
    import martianmap_astar as _cpp
except ImportError:  # extension not built: everything still works on skimage
    _cpp = None

log = logging.getLogger(__name__)

BACKENDS = ("auto", "cpp", "skimage")
UNREACHABLE_MSG = "no minimum-cost path was found to the specified end point"  # skimage's wording, kept for both


def resolve_backend(requested: str) -> str:
    """The router to use for a requested backend: "cpp" or "skimage". "auto" falls back to skimage silently;
    "cpp" without the extension raises ImportError rather than quietly running something else."""
    if requested not in BACKENDS:
        raise ValueError(f"route backend must be one of {BACKENDS}, got {requested!r}")
    if requested == "skimage":
        return "skimage"
    if _cpp is None:
        if requested == "cpp":
            raise ImportError("route.backend is 'cpp' but the C++ extension isn't installed (uv pip install ./cpp)")
        return "skimage"
    return "cpp"


@cache
def default_backend() -> str:
    """The router from config.yaml (`route.backend`, default "auto"), resolved once and logged."""
    requested = load_config().get("route", {}).get("backend", "auto")
    backend = resolve_backend(requested)
    log.info("route backend: %s (requested %r%s)", backend, requested,
             "" if _cpp is not None else "; C++ extension not installed")
    return backend


def _check_endpoint(cost: np.ndarray, name: str, rc: tuple[int, int]) -> None:
    r, c = rc
    if not (0 <= r < cost.shape[0] and 0 <= c < cost.shape[1]):
        raise ValueError(f"{name} {(r, c)} is outside the map")
    if not np.isfinite(cost[r, c]) or cost[r, c] < 0:
        raise ValueError(f"{name} {(r, c)} is on an impassable or no-data cell")


def least_cost_route(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
                     backend: str | None = None) -> np.ndarray:
    """(N, 2) row/col path minimising summed cost (8-connected, diagonal steps cost sqrt(2)).

    A step between neighbours costs the mean of their two costs x step length; inf, NaN and negative cells are
    impassable. backend: "auto", "cpp" or "skimage"; None = config.yaml `route.backend`.
    Raises ValueError if an endpoint is outside the map or impassable, or the goal is unreachable.
    """
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    _check_endpoint(cost, "start", start)
    _check_endpoint(cost, "goal", goal)
    which = default_backend() if backend is None else resolve_backend(backend)

    if which == "cpp":
        res = _cpp.route(cost, start, goal)
        if res["status"] != "found":
            raise ValueError(UNREACHABLE_MSG)
        return res["path"]

    if np.isnan(cost).any():  # NaN segfaults route_through_array (kills the process): treat it as impassable
        cost = np.where(np.isnan(cost), np.inf, cost)
    path, _ = route_through_array(cost, start, goal, fully_connected=True, geometric=True)
    return np.asarray(path)


def straight_line(start: tuple[int, int], goal: tuple[int, int]) -> np.ndarray:
    """(N, 2) row/col cells on the straight line from start to goal."""
    return np.stack(line(*start, *goal), axis=1)


def path_stats(path: np.ndarray, slope: np.ndarray, dem: np.ndarray, cost: np.ndarray, cell_m: float,
               caution_deg: float) -> dict[str, float]:
    """Length, climb, slope and hazard figures along a path; summed cost uses the true cost map."""
    s = slope[path[:, 0], path[:, 1]]
    z = dem[path[:, 0], path[:, 1]]
    c = cost[path[:, 0], path[:, 1]]
    steps = np.hypot(*np.diff(path, axis=0).T) * cell_m
    blocked = ~np.isfinite(c)
    return {
        "length_m": float(steps.sum()),
        "climb_m": float(np.nansum(np.clip(np.diff(z), 0, None))),
        "max_slope_deg": float(np.nanmax(s)) if np.isfinite(s).any() else float("nan"),
        "pct_caution_or_worse": float(100 * np.mean(blocked | (s >= caution_deg))),
        "impassable_cells": int(blocked.sum()),
        # step cost = mean of the two cells' costs x step length (how route_through_array charges it)
        "cost": float(np.sum((c[:-1] + c[1:]) / 2 * steps)),
    }
