"""Benchmark the two routers (C++ A* vs skimage) on the app's real cost maps (app/data/layers.npz).

Both routers run on the same fixed-seed pairs on every map. Reports per-route time, the C++/skimage speed-up,
how much of the grid A* had to expand, and how that depends on route length. Needs the C++ extension.

  python scripts/bench_route.py [--pairs 50]   # writes data/processed/eval/route_bench.json
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from martianmap.config import load_config, repo_path
from martianmap.terrain import route as route_mod
from martianmap.terrain.route import least_cost_route

from route_baseline import app_costs, pairs_passable_everywhere  # scripts/ is on sys.path when run as a script

log = logging.getLogger(__name__)


def timed(fn, *args, **kwargs) -> tuple[float, object]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return time.perf_counter() - t0, out


def summarize(rows: list[dict]) -> dict:
    sk, cpp, raw = (np.array([r[k] for r in rows]) for k in ("skimage_s", "cpp_s", "cpp_raw_s"))
    exp = np.array([r["expanded_pct"] for r in rows])
    return {
        "n": len(rows),
        "skimage_median_s": float(np.median(sk)), "skimage_p90_s": float(np.percentile(sk, 90)),
        "cpp_median_s": float(np.median(cpp)), "cpp_p90_s": float(np.percentile(cpp, 90)),
        "speedup_median": float(np.median(sk / cpp)), "speedup_min": float(np.min(sk / cpp)),
        "wrapper_overhead_median_ms": float(np.median(cpp - raw) * 1e3),
        "expanded_pct_median": float(np.median(exp)), "expanded_pct_p90": float(np.percentile(exp, 90)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=repo_path("data/processed/eval/route_bench.json"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if route_mod._cpp is None:
        raise SystemExit("C++ extension not installed (uv pip install ./cpp)")

    cfg = load_config()
    costs, cell = app_costs(cfg)
    d = cfg["dtm_free"]["pair_dist_m"]
    pairs = pairs_passable_everywhere(costs, args.pairs, (d[0] / cell, d[1] / cell), args.seed)
    least_cost_route(costs["T"], *pairs[0], backend="cpp")  # warm-up (page in the arrays)
    least_cost_route(costs["T"], *pairs[0], backend="skimage")

    rows = []
    for start, goal in tqdm(pairs, desc="pairs"):
        dist_m = float(np.hypot(start[0] - goal[0], start[1] - goal[1]) * cell)
        for key, cost in costs.items():
            passable = int(np.isfinite(cost).sum())
            t_sk, _ = timed(least_cost_route, cost, start, goal, backend="skimage")
            t_cpp, _ = timed(least_cost_route, cost, start, goal, backend="cpp")
            t_raw, res = timed(route_mod._cpp.route, cost, start, goal)
            rows.append({"map": key, "start": start, "goal": goal, "dist_m": dist_m, "skimage_s": t_sk,
                         "cpp_s": t_cpp, "cpp_raw_s": t_raw, "expanded": res["expanded"],
                         "expanded_pct": 100 * res["expanded"] / passable})

    by_map = {k: summarize([r for r in rows if r["map"] == k]) for k in costs}
    bins = [(2000, 3000), (3000, 4000), (4000, 5000), (5000, 6001)]
    by_dist = {f"{lo / 1000:g}-{min(hi, 6000) / 1000:g} km": summarize([r for r in rows if lo <= r["dist_m"] < hi])
               for lo, hi in bins if any(lo <= r["dist_m"] < hi for r in rows)}
    out = {"grid_shape": list(costs["T"].shape), "cell_m": cell, "pairs": len(pairs), "all": summarize(rows),
           "by_map": by_map, "by_distance": by_dist, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))

    hdr = f"{'':10s} {'skimage med/p90':>17s} {'C++ med/p90':>15s} {'speed-up med (min)':>19s} {'expanded med/p90':>17s}"
    for title, table in (("by map", by_map), ("by distance", by_dist), ("all", {"all routes": out["all"]})):
        log.info("\n%s\n%s", title, hdr)
        for k, s in table.items():
            log.info("%-10s %7.0f / %4.0f ms %6.0f / %4.0f ms %10.1fx (%4.1fx) %8.0f%% / %3.0f%%", k,
                     s["skimage_median_s"] * 1e3, s["skimage_p90_s"] * 1e3, s["cpp_median_s"] * 1e3,
                     s["cpp_p90_s"] * 1e3, s["speedup_median"], s["speedup_min"], s["expanded_pct_median"],
                     s["expanded_pct_p90"])
    log.info("\nleast_cost_route overhead over the raw C++ call (endpoint checks), median: %.2f ms", out["all"]["wrapper_overhead_median_ms"])
    log.info("%d pairs x %d maps -> %s", len(pairs), len(costs), args.out)


if __name__ == "__main__":
    main()
