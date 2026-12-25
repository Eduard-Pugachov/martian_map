// Tests for astar.cpp: hand-made cases plus random grids checked against an independent plain Dijkstra.
// No test framework: each CHECK that fails prints its line, and main returns the number of failures.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "astar.hpp"

using martianmap::astar;
using martianmap::RouteResult;
using martianmap::Status;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double SQRT2 = 1.4142135623730951;
int failures = 0, checks = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

bool close(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

struct Grid {
    std::int64_t rows, cols;
    std::vector<double> c;
    Grid(std::int64_t r, std::int64_t cl, double fill = 1.0) : rows(r), cols(cl), c(r * cl, fill) {}
    double& at(std::int64_t r, std::int64_t cl) { return c[r * cols + cl]; }
    std::int64_t id(std::int64_t r, std::int64_t cl) const { return r * cols + cl; }
    RouteResult route(std::int64_t r0, std::int64_t c0, std::int64_t r1, std::int64_t c1) const {
        return astar(c.data(), rows, cols, id(r0, c0), id(r1, c1));
    }
};

bool passable(double v) { return std::isfinite(v) && v >= 0; }

// The route's cost recomputed from the grid; NaN if any step is not a move to a passable 8-neighbour.
double path_cost(const Grid& g, const std::vector<std::int64_t>& path) {
    double total = 0;
    for (std::size_t i = 0; i < path.size(); ++i) {
        if (!passable(g.c[path[i]])) return NAN;
        if (i == 0) continue;
        const std::int64_t dr = path[i] / g.cols - path[i - 1] / g.cols, dc = path[i] % g.cols - path[i - 1] % g.cols;
        if (std::llabs(dr) > 1 || std::llabs(dc) > 1 || (dr == 0 && dc == 0)) return NAN;
        total += 0.5 * (g.c[path[i]] + g.c[path[i - 1]]) * ((dr && dc) ? SQRT2 : 1.0);
    }
    return total;
}

// Every property a Found route must have: right endpoints, valid steps, reported cost = recomputed cost.
void check_valid(const Grid& g, const RouteResult& res, std::int64_t start, std::int64_t goal) {
    CHECK(res.status == Status::Found);
    if (res.status != Status::Found) return;
    CHECK(!res.path.empty() && res.path.front() == start && res.path.back() == goal);
    const double pc = path_cost(g, res.path);
    CHECK(!std::isnan(pc) && close(pc, res.cost));
}

// Independent reference: textbook Dijkstra with the same step costs, no heuristic. Returns INF if unreachable.
double dijkstra(const Grid& g, std::int64_t start, std::int64_t goal) {
    std::vector<double> dist(g.c.size(), INF);
    using Item = std::pair<double, std::int64_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[start] = 0;
    pq.push({0, start});
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        if (u == goal) return d;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                const std::int64_t r = u / g.cols + dr, c = u % g.cols + dc;
                if ((!dr && !dc) || r < 0 || r >= g.rows || c < 0 || c >= g.cols) continue;
                const std::int64_t v = r * g.cols + c;
                if (!passable(g.c[v])) continue;
                const double nd = d + 0.5 * (g.c[u] + g.c[v]) * ((dr && dc) ? SQRT2 : 1.0);
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.push({nd, v});
                }
            }
        }
    }
    return INF;
}

bool contains(const std::vector<std::int64_t>& path, std::int64_t cell) {
    for (auto p : path) if (p == cell) return true;
    return false;
}

// ---- hand-made cases (the first three mirror tests/test_route.py) ----

void test_wall_with_gap() {
    Grid g(7, 7);
    for (int r = 0; r < 7; ++r) g.at(r, 3) = INF;
    g.at(6, 3) = 1.0;  // only way through is the bottom row
    const auto res = g.route(0, 0, 0, 6);
    check_valid(g, res, g.id(0, 0), g.id(0, 6));
    CHECK(contains(res.path, g.id(6, 3)));
}

void test_cheap_detour() {
    Grid g(5, 9);
    for (int r = 0; r < 3; ++r) g.at(r, 4) = 50.0;  // expensive band, cheap gap at the bottom
    const auto res = g.route(0, 0, 0, 8);
    check_valid(g, res, g.id(0, 0), g.id(0, 8));
    for (auto p : res.path) CHECK(g.c[p] == 1.0);
}

void test_unreachable_and_blocked() {
    Grid g(3, 3);
    for (int r = 0; r < 3; ++r) g.at(r, 1) = INF;
    const auto res = g.route(0, 0, 0, 2);
    CHECK(res.status == Status::Unreachable && res.path.empty());

    Grid b(3, 3);
    b.at(2, 2) = INF;
    CHECK(b.route(0, 0, 2, 2).status == Status::BlockedGoal);
    CHECK(b.route(2, 2, 0, 0).status == Status::BlockedStart);
    b.at(0, 0) = NAN;  // NaN crashes skimage; here it is just impassable
    CHECK(b.route(0, 0, 1, 1).status == Status::BlockedStart);
    b.at(0, 0) = -1.0;  // negative = impassable, as in skimage
    CHECK(b.route(0, 0, 1, 1).status == Status::BlockedStart);
}

void test_nan_and_negative_walls() {
    for (double wall : {std::nan(""), -1.0}) {
        Grid g(3, 3);
        for (int r = 0; r < 3; ++r) g.at(r, 1) = wall;
        CHECK(g.route(0, 0, 0, 2).status == Status::Unreachable);
    }
}

void test_start_equals_goal() {
    Grid g(2, 2);
    const auto res = g.route(1, 1, 1, 1);
    CHECK(res.status == Status::Found && res.path.size() == 1 && res.cost == 0.0);
}

void test_exact_step_costs() {
    Grid g(1, 3);
    g.c = {1, 3, 5};
    const auto res = g.route(0, 0, 0, 2);
    check_valid(g, res, 0, 2);
    CHECK(close(res.cost, (1 + 3) / 2.0 + (3 + 5) / 2.0));  // = 6, same as skimage
    Grid d(2, 2);
    CHECK(close(d.route(0, 0, 1, 1).cost, SQRT2));
}

void test_strips() {
    Grid row(1, 50), col(50, 1);
    const auto a = row.route(0, 0, 0, 49), b = col.route(0, 0, 49, 0);
    check_valid(row, a, 0, 49);
    check_valid(col, b, 0, 49);
    CHECK(a.path.size() == 50 && close(a.cost, 49));
    CHECK(b.path.size() == 50 && close(b.cost, 49));
}

void test_diagonal_between_walls_allowed() {
    // skimage allows this corner cut, so we do too (matching it is what keeps the app's numbers unchanged)
    Grid g(2, 2);
    g.at(0, 1) = INF;
    g.at(1, 0) = INF;
    const auto res = g.route(0, 0, 1, 1);
    check_valid(g, res, g.id(0, 0), g.id(1, 1));
    CHECK(res.path.size() == 2 && close(res.cost, SQRT2));
}

void test_serpentine_detour() {
    // Walls on every other row with the gap alternating sides: the only route snakes through the whole grid.
    Grid g(11, 15);
    for (int r = 1; r < 11; r += 2) {
        for (int c = 0; c < 15; ++c) g.at(r, c) = INF;
        g.at(r, (r / 2) % 2 == 0 ? 14 : 0) = 1.0;
    }
    const auto res = g.route(0, 0, 10, 0);
    check_valid(g, res, g.id(0, 0), g.id(10, 0));
    CHECK(close(res.cost, dijkstra(g, g.id(0, 0), g.id(10, 0))));
    CHECK(res.path.size() > 5 * 14);  // it really went back and forth
}

void test_float_matches_double() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(1.0f, 4.0f);
    std::vector<float> f(30 * 40);
    std::vector<double> d(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) d[i] = f[i] = u(rng);
    const auto a = astar(f.data(), 30, 40, 0, 30 * 40 - 1), b = astar(d.data(), 30, 40, 0, 30 * 40 - 1);
    CHECK(a.status == Status::Found && close(a.cost, b.cost) && a.path == b.path);
}

void test_invalid_arguments_throw() {
    Grid g(3, 3);
    auto throws = [](auto fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    CHECK(throws([&] { astar(g.c.data(), 0, 3, 0, 0); }));
    CHECK(throws([&] { astar(g.c.data(), 3, 3, -1, 0); }));
    CHECK(throws([&] { astar(g.c.data(), 3, 3, 0, 9); }));
}

void test_heuristic_saves_work() {
    // Open 200 x 200 grid, route across the middle: A* should settle far fewer cells than the 40,000 Dijkstra would.
    Grid g(200, 200);
    const auto res = g.route(100, 0, 100, 199);
    check_valid(g, res, g.id(100, 0), g.id(100, 199));
    CHECK(close(res.cost, 199));
    CHECK(res.expanded < 200 * 200 / 10);
    std::printf("  open 200x200 grid: %lld of %d cells settled\n", static_cast<long long>(res.expanded), 200 * 200);
}

// ---- random grids vs the reference Dijkstra ----

void test_random_grids_match_dijkstra() {
    std::mt19937 rng(12345);
    const double levels[] = {1.0, 1.0, 1.0, 3.0, 50.0};  // like the app's class costs, plus walls
    int found = 0, unreachable = 0;
    for (int trial = 0; trial < 500; ++trial) {
        const int rows = 1 + rng() % 40, cols = 1 + rng() % 40;
        const double wall_p = (rng() % 40) / 100.0;  // 0-39% walls
        const bool smooth = trial % 2;               // half continuous costs (like slope), half class levels
        Grid g(rows, cols);
        std::uniform_real_distribution<double> u(0, 1);
        for (auto& v : g.c) v = u(rng) < wall_p ? INF : smooth ? 1.0 + 9.0 * u(rng) : levels[rng() % 5];
        const std::int64_t s = rng() % g.c.size(), t = rng() % g.c.size();
        g.c[s] = g.c[t] = 1.0;  // endpoints passable; blocked endpoints are tested above

        const auto res = astar(g.c.data(), rows, cols, s, t);
        const double ref = dijkstra(g, s, t);
        if (std::isinf(ref)) {
            CHECK(res.status == Status::Unreachable);
            ++unreachable;
        } else {
            check_valid(g, res, s, t);
            CHECK(close(res.cost, ref));
            if (!close(res.cost, ref)) std::printf("  trial %d: astar %.12g vs dijkstra %.12g\n", trial, res.cost, ref);
            ++found;
        }
    }
    std::printf("  random grids: %d routes matched Dijkstra, %d unreachable both ways\n", found, unreachable);
}

}  // namespace

int main() {
    test_wall_with_gap();
    test_cheap_detour();
    test_unreachable_and_blocked();
    test_nan_and_negative_walls();
    test_start_equals_goal();
    test_exact_step_costs();
    test_strips();
    test_diagonal_between_walls_allowed();
    test_serpentine_detour();
    test_float_matches_double();
    test_invalid_arguments_throw();
    test_heuristic_saves_work();
    test_random_grids_match_dijkstra();
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
