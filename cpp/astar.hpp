// Least-cost 8-connected routes on a cost grid (A*). No Python dependency: the binding wraps this.
#pragma once

#include <cstdint>
#include <vector>

namespace martianmap {

enum class Status { Found, Unreachable, BlockedStart, BlockedGoal };

struct RouteResult {
    Status status = Status::Unreachable;
    std::vector<std::int64_t> path;  // row-major cell indices (r * cols + c), start..goal; empty unless Found
    double cost = 0.0;               // optimal summed step cost
    std::int64_t expanded = 0;       // cells settled by the search (a measure of search effort)
};

// Least-cost route from start to goal on a row-major rows x cols grid.
//
// Step cost matches skimage's MCP_Geometric (route_through_array with fully_connected=True, geometric=True):
// moving between neighbours a and b costs (cost[a] + cost[b]) / 2 x step length, where the step is 1 for
// orthogonal and sqrt(2) for diagonal moves. A diagonal move is allowed even between two impassable cells.
// A cell is impassable if its cost is inf, NaN or negative.
//
// Heuristic: octile distance x the cheapest passable cell cost. It never overestimates and is consistent,
// so the route cost is optimal (equal to Dijkstra's); among equal-cost routes the path may differ.
//
// Throws std::invalid_argument for an empty grid or an endpoint outside it.
RouteResult astar(const double* cost, std::int64_t rows, std::int64_t cols, std::int64_t start, std::int64_t goal);
RouteResult astar(const float* cost, std::int64_t rows, std::int64_t cols, std::int64_t start, std::int64_t goal);

}  // namespace martianmap
