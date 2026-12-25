"""Reference route costs and timings from the current router, on the app's committed layers.

Phase 0 of the C++ A* rewrite: a new router must give the same optimal cost on every pair here (paths may differ,
since the crater floor has many near-equal corridors). Uses app/data/layers.npz, so it runs without the raw data.

  python scripts/route_baseline.py            # writes tests/data/route_baseline.json
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from martianmap.config import load_config, repo_path
from martianmap.terrain.compare_routes import build_costs
from martianmap.terrain.costmap import landform_multiplier
from martianmap.terrain.route import least_cost_route

log = logging.getLogger(__name__)


def app_costs(cfg: dict) -> tuple[dict[str, np.ndarray], float]:
    """The same cost maps the app routes on (T, P, P@t, ...), built exactly as app/app.py does."""
    b = np.load(repo_path(cfg["app"]["bundle"]))
    classes = tuple(str(c) for c in b["landform_classes"])
    mult = landform_multiplier(b["landform"], classes, cfg["cost"]["landform_multiplier"])
    t = cfg["dtm_free"]["hazard_prob_threshold"]
    costs, _ = build_costs(b["slope"], b["pred"], b["p_hazard"].astype(np.float32), mult, cfg, float(b["cell_m"]), [t])
    return costs, float(b["cell_m"])


def path_cost(cost: np.ndarray, path: np.ndarray) -> float:
    """Summed step cost of a path: mean of the two cells' costs x step length in cells (1 or sqrt 2)."""
    c = cost[path[:, 0], path[:, 1]].astype(np.float64)
    steps = np.hypot(*np.diff(path, axis=0).T)
    return float(np.sum((c[:-1] + c[1:]) / 2 * steps))


def pairs_passable_everywhere(costs: dict, n: int, dist_cells: tuple[float, float], seed: int) -> list[tuple]:
    """Fixed-seed start/goal pairs, both ends finite in every cost map, dist_cells apart."""
    ok = np.argwhere(np.logical_and.reduce([np.isfinite(v) for v in costs.values()]))
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        a, b = ok[rng.integers(len(ok))], ok[rng.integers(len(ok))]
        if dist_cells[0] <= np.hypot(*(a - b)) <= dist_cells[1]:
            out.append((tuple(int(v) for v in a), tuple(int(v) for v in b)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=30, help="random pairs (each routed on every cost map)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=Path, default=repo_path("tests/data/route_baseline.json"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    costs, cell = app_costs(cfg)
    d = cfg["dtm_free"]["pair_dist_m"]
    pairs = pairs_passable_everywhere(costs, args.pairs, (d[0] / cell, d[1] / cell), args.seed)

    rows, times = [], {k: [] for k in costs}
    for start, goal in tqdm(pairs, desc="pairs"):
        row = {"start": start, "goal": goal, "cost": {}, "n_cells": {}}
        for k, c in costs.items():
            t0 = time.perf_counter()
            try:
                p = least_cost_route(c, start, goal)
            except ValueError:
                row["cost"][k], row["n_cells"][k] = None, None  # unreachable
                continue
            times[k].append(time.perf_counter() - t0)
            row["cost"][k], row["n_cells"][k] = path_cost(c, p), int(len(p))
        rows.append(row)

    timing = {k: {"median_s": float(np.median(v)), "max_s": float(np.max(v))} for k, v in times.items() if v}
    out = {
        "router": "skimage.graph.route_through_array (fully_connected, geometric)",
        "grid_shape": list(next(iter(costs.values())).shape),
        "cell_m": cell, "seed": args.seed, "keys": list(costs), "timing": timing, "pairs": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for k, t in timing.items():
        log.info("%-6s median %.3f s  max %.3f s", k, t["median_s"], t["max_s"])
    n_unreach = sum(v is None for r in rows for v in r["cost"].values())
    log.info("%d pairs x %d maps, %d unreachable -> %s", len(rows), len(costs), n_unreach, args.out)


if __name__ == "__main__":
    main()
