#include "astar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>

namespace martianmap {
namespace {

constexpr double kSqrt2 = 1.4142135623730951;
constexpr double kInf = std::numeric_limits<double>::infinity();

// The 8 neighbour offsets; diagonal ones cost sqrt(2) x the mean cell cost.
constexpr int kDr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
constexpr int kDc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

template <typename T>
bool passable(T c) {
    return std::isfinite(c) && c >= 0;
}

// Octile distance: the length of the shortest 8-connected path on an empty grid.
double octile(std::int64_t dr, std::int64_t dc) {
    const std::int64_t a = std::llabs(dr), b = std::llabs(dc);
    const std::int64_t lo = std::min(a, b), hi = std::max(a, b);
    return static_cast<double>(hi - lo) + kSqrt2 * static_cast<double>(lo);
}

struct Node {
    double f;  // g + h
    double h;
    std::int64_t cell;
};

// Min-heap on f; on ties prefer the smaller h (the node closer to the goal), which cuts expansions.
struct Worse {
    bool operator()(const Node& a, const Node& b) const { return a.f > b.f || (a.f == b.f && a.h > b.h); }
};

void check_endpoint(const char* name, std::int64_t cell, std::int64_t n) {
    if (cell < 0 || cell >= n) {
        throw std::invalid_argument(std::string(name) + " cell " + std::to_string(cell) + " is outside the grid");
    }
}

template <typename T>
RouteResult search(const T* cost, std::int64_t rows, std::int64_t cols, std::int64_t start, std::int64_t goal) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("grid must have at least one row and one column");
    const std::int64_t n = rows * cols;
    check_endpoint("start", start, n);
    check_endpoint("goal", goal, n);

    RouteResult res;
    if (!passable(cost[start])) {
        res.status = Status::BlockedStart;
        return res;
    }
    if (!passable(cost[goal])) {
        res.status = Status::BlockedGoal;
        return res;
    }

    double cmin = kInf;  // finite: at least the start cell is passable
    for (std::int64_t i = 0; i < n; ++i) {
        if (passable(cost[i]) && cost[i] < cmin) cmin = static_cast<double>(cost[i]);
    }
    const std::int64_t gr = goal / cols, gc = goal % cols;
    auto heuristic = [&](std::int64_t cell) { return cmin * octile(cell / cols - gr, cell % cols - gc); };

    std::vector<double> g(n, kInf);
    std::vector<std::int64_t> parent(n, -1);
    std::vector<std::uint8_t> closed(n, 0);
    std::priority_queue<Node, std::vector<Node>, Worse> open;

    g[start] = 0.0;
    open.push({heuristic(start), heuristic(start), start});
    while (!open.empty()) {
        const Node cur = open.top();
        open.pop();
        if (closed[cur.cell]) continue;  // stale entry: the cell was settled via a cheaper one
        closed[cur.cell] = 1;
        ++res.expanded;
        if (cur.cell == goal) break;

        const std::int64_t r = cur.cell / cols, c = cur.cell % cols;
        const double here = static_cast<double>(cost[cur.cell]);
        for (int k = 0; k < 8; ++k) {
            const std::int64_t nr = r + kDr[k], nc = c + kDc[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            const std::int64_t nb = nr * cols + nc;
            if (closed[nb] || !passable(cost[nb])) continue;
            const double step = (kDr[k] != 0 && kDc[k] != 0) ? kSqrt2 : 1.0;
            const double ng = g[cur.cell] + 0.5 * (here + static_cast<double>(cost[nb])) * step;
            if (ng < g[nb]) {
                g[nb] = ng;
                parent[nb] = cur.cell;
                const double h = heuristic(nb);
                open.push({ng + h, h, nb});
            }
        }
    }

    if (!closed[goal]) {
        res.status = Status::Unreachable;
        return res;
    }
    res.status = Status::Found;
    res.cost = g[goal];
    for (std::int64_t cell = goal; cell != -1; cell = parent[cell]) res.path.push_back(cell);
    std::reverse(res.path.begin(), res.path.end());
    return res;
}

}  // namespace

RouteResult astar(const double* cost, std::int64_t rows, std::int64_t cols, std::int64_t start, std::int64_t goal) {
    return search(cost, rows, cols, start, goal);
}

RouteResult astar(const float* cost, std::int64_t rows, std::int64_t cols, std::int64_t start, std::int64_t goal) {
    return search(cost, rows, cols, start, goal);
}

}  // namespace martianmap
