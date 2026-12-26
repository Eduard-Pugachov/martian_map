// Python binding for astar.cpp (nanobind): the module `martianmap_astar`.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "astar.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using martianmap::RouteResult;
using martianmap::Status;
using Cell = std::pair<std::int64_t, std::int64_t>;

namespace {

template <typename T>
using CostGrid = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

const char* status_name(Status s) {
    switch (s) {
        case Status::Found: return "found";
        case Status::Unreachable: return "unreachable";
        case Status::BlockedStart: return "blocked_start";
        case Status::BlockedGoal: return "blocked_goal";
    }
    return "unknown";
}

std::int64_t linear_index(const char* name, Cell rc, std::int64_t rows, std::int64_t cols) {
    if (rc.first < 0 || rc.first >= rows || rc.second < 0 || rc.second >= cols) {
        throw nb::value_error((std::string(name) + " (" + std::to_string(rc.first) + ", " +
                               std::to_string(rc.second) + ") is outside the " + std::to_string(rows) + " x " +
                               std::to_string(cols) + " grid").c_str());
    }
    return rc.first * cols + rc.second;
}

// The path as an (N, 2) int64 NumPy array of (row, col); NumPy owns the memory through a capsule.
nb::object path_array(const RouteResult& res, std::int64_t cols) {
    auto* rc = new std::vector<std::int64_t>(2 * res.path.size());
    for (std::size_t i = 0; i < res.path.size(); ++i) {
        (*rc)[2 * i] = res.path[i] / cols;
        (*rc)[2 * i + 1] = res.path[i] % cols;
    }
    nb::capsule owner(rc, [](void* p) noexcept { delete static_cast<std::vector<std::int64_t>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, std::int64_t, nb::ndim<2>>(rc->data(), {res.path.size(), 2}, owner));
}

template <typename T>
nb::dict route(CostGrid<T> cost, Cell start, Cell goal) {
    const auto rows = static_cast<std::int64_t>(cost.shape(0)), cols = static_cast<std::int64_t>(cost.shape(1));
    const std::int64_t s = linear_index("start", start, rows, cols), t = linear_index("goal", goal, rows, cols);
    RouteResult res;
    {
        nb::gil_scoped_release no_gil;  // pure C++ from here: other Python threads (e.g. Gradio requests) can run
        res = martianmap::astar(cost.data(), rows, cols, s, t);
    }
    nb::dict out;
    out["status"] = status_name(res.status);
    out["path"] = path_array(res, cols);
    out["cost"] = res.cost;
    out["expanded"] = res.expanded;
    return out;
}

constexpr const char* kDoc = R"doc(Least-cost 8-connected route on a 2-D cost grid (A*).

Same step cost as skimage.graph.route_through_array(fully_connected=True, geometric=True): moving between
neighbours a and b costs (cost[a] + cost[b]) / 2 x step length (1, or sqrt(2) diagonally). Cells with inf,
NaN or negative cost are impassable. The returned cost is optimal; among equal-cost routes the path can differ
from skimage's.

Args:
    cost: 2-D float64 or float32 array (other dtypes and non-contiguous arrays are copied to float64).
    start, goal: (row, col) cells.

Returns:
    dict with "status" ("found", "unreachable", "blocked_start" or "blocked_goal"), "path" ((N, 2) int64
    rows/cols from start to goal; empty unless found), "cost" (float) and "expanded" (cells settled).

Raises:
    ValueError: start or goal outside the grid, or an empty grid.)doc";

}  // namespace

NB_MODULE(martianmap_astar, m) {
    m.doc() = "C++ A* least-cost routing on cost grids, for martianmap.";
    // Overloads are tried in order: exact float64, exact float32, then anything NumPy can convert to float64.
    m.def("route", &route<double>, "cost"_a, "start"_a, "goal"_a, kDoc);
    m.def("route", &route<float>, "cost"_a.noconvert(), "start"_a, "goal"_a);
}
