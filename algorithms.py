"""
algorithms.py - route planning (Normal, BFS, A*) and ambulance allocation.

All three route methods use the SAME graph (built from data.ROADS).
"""
import heapq
import math
from collections import deque

from data import (AREAS, COORDS, HOSPITAL_ID, HOSPITAL_NAME, NORMAL_ROUTES,
                  ROADS, SEVERITY_WEIGHT, TRAFFIC_MULTIPLIER)

NAMES = {a["id"]: a["name"] for a in AREAS}
NAMES[HOSPITAL_ID] = HOSPITAL_NAME


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph(roads=ROADS):
    """Adjacency dictionary: graph[u][v] = {"distance": km, "traffic": level}.
    Roads are two-way, so each road is stored in both directions."""
    graph = {}
    for a, b, distance, traffic in roads:
        graph.setdefault(a, {})[b] = {"distance": distance, "traffic": traffic}
        graph.setdefault(b, {})[a] = {"distance": distance, "traffic": traffic}
    return graph


GRAPH = build_graph()


def road_cost(distance, traffic):
    """Traffic-weighted cost of one road = distance x traffic multiplier."""
    return distance * TRAFFIC_MULTIPLIER[traffic]


def validate_data():
    """Sanity checks on the sample data. Raises AssertionError if broken."""
    for a, b, d, t in ROADS:
        assert a in COORDS and b in COORDS, f"unknown node in road {a}-{b}"
        assert t in TRAFFIC_MULTIPLIER, f"bad traffic level on {a}-{b}"
        # A* heuristic is only safe if no road is shorter than a straight line.
        assert d >= straight_line(a, b) - 1e-9, f"road {a}-{b} shorter than straight line"
    for start, path in NORMAL_ROUTES.items():
        assert path[0] == start and path[-1] == HOSPITAL_ID
        for u, v in zip(path, path[1:]):
            assert v in GRAPH[u], f"normal route uses missing road {u}-{v}"


# ---------------------------------------------------------------------------
# Route details (distance, traffic, cost) - works for ANY path
# ---------------------------------------------------------------------------
def route_details(path):
    """Walk along a path and add up distance and cost using the real graph."""
    segments = []
    total_distance = 0
    total_cost = 0
    traffic_count = {"Low": 0, "Medium": 0, "High": 0}
    for u, v in zip(path, path[1:]):
        road = GRAPH[u][v]
        cost = road_cost(road["distance"], road["traffic"])
        segments.append({"from": NAMES[u], "to": NAMES[v],
                         "distance": road["distance"],
                         "traffic": road["traffic"], "cost": cost})
        total_distance += road["distance"]
        total_cost += cost
        traffic_count[road["traffic"]] += 1
    return {
        "path": path,
        "names": [NAMES[n] for n in path],
        "segments": segments,
        "hops": len(path) - 1,          # number of roads used
        "distance": total_distance,
        "cost": total_cost,
        "traffic_count": traffic_count,
    }


# ---------------------------------------------------------------------------
# A. Normal route
# ---------------------------------------------------------------------------
def normal_route(start):
    return route_details(NORMAL_ROUTES[start])


# ---------------------------------------------------------------------------
# B. Breadth-First Search
#    Explores level by level, so it finds the path with the FEWEST ROADS.
#    It ignores kilometres and traffic, so it is NOT guaranteed to be the
#    shortest-distance or cheapest route in this weighted graph.
# ---------------------------------------------------------------------------
def bfs(start, goal=HOSPITAL_ID):
    queue = deque([start])
    parent = {start: None}          # also acts as the "visited" set
    expanded = 0
    while queue:
        node = queue.popleft()      # FIFO queue = level-by-level search
        expanded += 1
        if node == goal:
            break
        for neighbour in sorted(GRAPH[node]):   # sorted -> same result every run
            if neighbour not in parent:
                parent[neighbour] = node
                queue.append(neighbour)
    return _rebuild_path(parent, goal), expanded


# ---------------------------------------------------------------------------
# C. A* search
#    f(n) = g(n) + h(n)
#      g = real cost so far (distance x traffic multiplier)
#      h = straight-line distance to the hospital x smallest multiplier (1)
#    h never overestimates: a real road is at least as long as a straight line
#    and every multiplier is at least 1. So A* returns the minimum-cost route.
# ---------------------------------------------------------------------------
def straight_line(a, b):
    (x1, y1), (x2, y2) = COORDS[a], COORDS[b]
    return math.hypot(x1 - x2, y1 - y2)


def heuristic(node, goal):
    return straight_line(node, goal) * min(TRAFFIC_MULTIPLIER.values())


def astar(start, goal=HOSPITAL_ID):
    # Priority queue entries: (f, g, node). Smallest f is explored first.
    open_list = [(heuristic(start, goal), 0, start)]
    best_g = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0
    while open_list:
        f, g, node = heapq.heappop(open_list)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            break
        for neighbour in sorted(GRAPH[node]):
            road = GRAPH[node][neighbour]
            new_g = g + road_cost(road["distance"], road["traffic"])
            if new_g < best_g.get(neighbour, float("inf")):
                best_g[neighbour] = new_g
                parent[neighbour] = node
                heapq.heappush(open_list,
                               (new_g + heuristic(neighbour, goal), new_g, neighbour))
    return _rebuild_path(parent, goal), expanded


def _rebuild_path(parent, goal):
    """Follow the parent links backwards from the goal to the start."""
    if goal not in parent:
        return None
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


def compare_routes(start):
    """Run all three methods for one starting area (used by the Route page)."""
    bfs_path, bfs_expanded = bfs(start)
    astar_path, astar_expanded = astar(start)
    results = [
        dict(route_details(NORMAL_ROUTES[start]), key="normal", label="Normal Route", expanded=None,
             note="Predefined main-road route."),
        dict(route_details(bfs_path), key="bfs", label="BFS", expanded=bfs_expanded,
             note="Fewest roads. Ignores distance and traffic."),
        dict(route_details(astar_path), key="astar", label="A*", expanded=astar_expanded,
             note="Lowest traffic-weighted cost."),
    ]
    best = min(r["cost"] for r in results)
    for r in results:
        r["is_best"] = r["cost"] == best
    return results


# ---------------------------------------------------------------------------
# Ambulance allocation (simple, explainable)
#   Step 1 (ML, in ml_model.py): the model predicts Low / Medium / High priority.
#   Step 2 (here): final allocation, using that predicted priority:
#       score = priority weight (Low 1, Medium 2, High 3) x population in thousands
#       share of ambulances = score / total of all scores
#   Rounding uses the "largest remainder" method so the total is EXACT.
#   `predictions` maps area id -> ML result. If it is missing (model unavailable),
#   the area's severity is used instead, so the page still works.
# ---------------------------------------------------------------------------
def allocate_ambulances(total, predictions=None):
    n = len(AREAS)
    predictions = predictions or {}

    def priority_of(area):
        ml = predictions.get(area["id"])
        return ml["label"] if ml else area["severity"]

    scores = {a["id"]: SEVERITY_WEIGHT[priority_of(a)] * a["population"] / 1000
              for a in AREAS}
    total_score = sum(scores.values())

    # Rule: if there are enough ambulances, every area gets at least 1.
    minimum = 1 if total >= n else 0
    spare = total - minimum * n

    shares = {i: spare * s / total_score for i, s in scores.items()}
    given = {i: minimum + math.floor(shares[i]) for i in scores}

    # Hand out the few ambulances left over to the biggest fractional parts.
    leftover = min(total - sum(given.values()), n)
    by_remainder = sorted(scores, key=lambda i: (-(shares[i] - math.floor(shares[i])),
                                                  -scores[i], i))
    for i in by_remainder[:leftover]:
        given[i] += 1

    rows = []
    for area in AREAS:
        ml = predictions.get(area["id"])
        priority = priority_of(area)
        rows.append({
            "area": area,
            "ml": ml,                                  # model prediction (or None)
            "priority": priority,                      # the priority used for allocation
            "weight": SEVERITY_WEIGHT[priority],
            "score": scores[area["id"]],
            "share_pct": scores[area["id"]] / total_score * 100,
            "ambulances": given[area["id"]],
        })
    rows.sort(key=lambda r: (-r["score"], r["area"]["id"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        a = row["area"]
        source = (f"ML predicted {row['priority']} priority ({row['ml']['confidence']:.0%} confidence)"
                  if row["ml"] else f"{row['priority']} severity (model unavailable)")
        row["why"] = (f"{source}, weight {row['weight']} x {a['population'] / 1000:g}k people "
                      f"= score {row['score']:g} ({row['share_pct']:.1f}% of total).")
    return rows
