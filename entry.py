"""Isoline Rail. Deterministic railway design from population cells and peaks.

Invoke with python entry.py city.json network.json. All distances are in km.
The only fixed vertices are the population peaks. The search first decides
which of them to connect, then optimizes the geometry and feeder trees.
"""
import json
import math
import os
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import networkx as nx
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# Reserve a little room for track sampling and later geometry simplification.
RADIUS = 0.999
DISK = 0.9965
STEPS = 120_000
STARTS = 10
SEED = 1107
ROUNDS = 500
TRUNK_PREMIUM = 0.47


@njit
def project(x, y, ax, ay, bx, by):
    """Return squared distance, closest point and fractional position on AB."""
    u, v = bx - ax, by - ay
    d2 = u*u + v*v
    t = 0.0 if d2 == 0 else max(0., min(1., ((x-ax)*u + (y-ay)*v) / d2))
    a, b = ax + t*u, ay + t*v
    return (x-a)**2 + (y-b)**2, a, b, t


@njit
def catchments(p, x, u, v):
    """Precompute the population cells reached by each possible peak link."""
    m, n = len(u), len(x)
    rows = np.empty((m, n), np.int32)
    sizes = np.zeros(m, np.int32)
    for e in range(m):
        a, b = u[e], v[e]
        for i in range(n):
            d2 = project(x[i, 0], x[i, 1], p[a, 0], p[a, 1], p[b, 0], p[b, 1])[0]
            if d2 <= RADIUS**2:
                rows[e, sizes[e]] = i
                sizes[e] += 1
    return rows, sizes


@njit
def update_cover(counts, e, sign, rows, sizes, w):
    """An overlapping catchment only contributes on the first or last link."""
    change = 0.
    if e < 0:
        return 0.
    for j in range(sizes[e]):
        i = rows[e, j]
        if counts[i] == 0:
            change += w[i]
        counts[i] += sign
        if counts[i] == 0:
            change -= w[i]
    return change


@njit
def inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch):
    """Measure connectivity, exposed length and weighted detour on the backbone."""
    degree, birth, low, parent, cursor, stack = scratch
    for i in range(n):
        degree[i] = 0
        birth[i] = -1
        cursor[i] = 0
    for k in range(count):
        e = active[k]
        a, b = u[e], v[e]
        adj[a, degree[a]] = b
        adj[b, degree[b]] = a
        degree[a] += 1
        degree[b] += 1

    # A DFS child that cannot reach its parent by another route marks a bridge.
    parent[0] = -1
    birth[0] = low[0] = stack[0] = 0
    depth, reached = 0, 1
    bridges = 0.
    while depth >= 0:
        i = stack[depth]
        if cursor[i] < degree[i]:
            j = adj[i, cursor[i]]
            cursor[i] += 1
            if birth[j] < 0:
                parent[j] = i
                birth[j] = low[j] = reached
                reached += 1
                depth += 1
                stack[depth] = j
            elif j != parent[i]:
                low[i] = min(low[i], birth[j])
        else:
            depth -= 1
            j = parent[i]
            if j >= 0:
                low[j] = min(low[j], low[i])
                if low[i] > birth[j]:
                    bridges += dist[i, j]
    if reached < n:
        return 1.e5, 1.e5

    # The backbone has at most 50 vertices. Reuse the same dense work array.
    paths[:, :] = 1.e6
    for i in range(n):
        paths[i, i] = 0.
        for t in range(degree[i]):
            j = adj[i, t]
            paths[i, j] = dist[i, j]
    for k in range(n):
        for i in range(n):
            via = paths[i, k]
            if via < 1.e6 and i != k:
                for j in range(n):
                    paths[i, j] = min(paths[i, j], via + paths[k, j])
    detour = 0.
    for i in range(n):
        for j in range(i):
            detour += pairs[i, j] * paths[i, j]
    return detour, bridges


@njit
def energy(length, pop, detour, bridges, price, goal, stretch, cut):
    return (length + price * max(0., goal - pop)
            + 35. * detour + 1600. * max(0., detour - stretch)
            + 2.3 * max(0., bridges - cut * length) + .04 * bridges)


@njit
def backbone(p, x, w, dist, pairs, initial, seed, price, goal, stretch, cut):
    """Anneal a connected graph. Scores use only the visible population data."""
    np.random.seed(seed)
    n = len(p)
    m = n * (n - 1) // 2
    u = np.empty(m, np.int32)
    v = np.empty(m, np.int32)
    index = np.empty((n, n), np.int32)
    active = np.empty(m + 1, np.int32)
    present = np.zeros(m, np.bool_)
    adj = np.empty((n, n), np.int32)
    scratch = np.empty((6, n), np.int32)
    paths = np.empty((n, n))
    near = np.empty((n, n), np.int32)
    for i in range(n):
        near[i] = np.argsort(dist[i])
    e = count = 0
    length = 0.
    for a in range(n):
        for b in range(a):
            u[e], v[e] = a, b
            index[a, b] = index[b, a] = e
            if initial[a, b]:
                active[count] = e
                count += 1
                present[e] = True
                length += dist[a, b]
            e += 1
    rows, sizes = catchments(p, x, u, v)
    counts = np.zeros(len(w), np.int32)
    pop = 0.
    for k in range(count):
        pop += update_cover(counts, active[k], 1, rows, sizes, w)
    det, exposed = inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch)
    cost = energy(length, pop, det, exposed, price, goal, stretch, cut)
    best = cost
    answer = active[:count].copy()
    exchange = .23

    for step in range(STEPS):
        temperature = 2.6 * math.exp(-4.6 * (step / STEPS))
        mode = np.random.random()
        if mode < exchange:
            # Exchange two edges to change the order of a loop without opening it.
            slot = np.random.randint(count)
            old = active[slot]
            a, b = u[old], v[old]
            if np.random.random() < .5:
                a, b = b, a
            c = near[a, 1 + np.random.randint(min(n - 1, 7))]
            if c == b or present[index[a, c]]:
                continue
            other = -1
            degree = 0
            for h in range(count):
                f = active[h]
                if u[f] == c or v[f] == c:
                    degree += 1
                    if np.random.randint(degree) == 0:
                        other = h
            if other < 0:
                continue
            old2 = active[other]
            d = u[old2] + v[old2] - c
            if d == a or d == b or present[index[b, d]]:
                continue
            new, new2 = index[a, c], index[b, d]
            trial_length = length - dist[a, b] - dist[c, d] + dist[a, c] + dist[b, d]
            if trial_length > length + 2. + 5. * temperature:
                continue
            active[slot] = new
            active[other] = new2
            trial_pop = pop + update_cover(counts, old, -1, rows, sizes, w)
            trial_pop += update_cover(counts, old2, -1, rows, sizes, w)
            trial_pop += (update_cover(counts, new, 1, rows, sizes, w)
                          + update_cover(counts, new2, 1, rows, sizes, w))
            det, bridge = inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch)
            trial = energy(trial_length, trial_pop, det, bridge, price, goal, stretch, cut)
            if trial <= cost or np.random.random() < math.exp((cost - trial) / temperature):
                length, pop, cost = trial_length, trial_pop, trial
                present[old] = present[old2] = False
                present[new] = present[new2] = True
                if trial < best:
                    best = trial
                    answer = active[:count].copy()
            else:
                update_cover(counts, new, -1, rows, sizes, w)
                update_cover(counts, new2, -1, rows, sizes, w)
                update_cover(counts, old, 1, rows, sizes, w)
                update_cover(counts, old2, 1, rows, sizes, w)
                active[slot], active[other] = old, old2
            continue

        # Single deletion, insertion or substitution, biased toward near peaks.
        mode = (mode - exchange) / (1. - exchange)
        remove = mode < .78 and count >= n
        add = mode > .23 or not remove
        old = new = -1
        slot = proposed = count
        trial_length = length
        if remove:
            slot = np.random.randint(count)
            old = active[slot]
            trial_length -= dist[u[old], v[old]]
        if add:
            if remove and mode < .57:
                a, b = u[old], v[old]
                if np.random.random() < .5:
                    a, b = b, a
                q = b if mode < .43 else a
                b = near[q, 1 + np.random.randint(min(n - 1, 5))]
            else:
                a = np.random.randint(n)
                b = near[a, 1 + int(min(n-1, 12) * np.random.random()**1.5)]
            if a == b:
                continue
            new = index[a, b]
            if present[new]:
                continue
            active[slot] = new
            trial_length += dist[a, b]
            if not remove:
                proposed += 1
        else:
            proposed -= 1
            active[slot] = active[proposed]
        trial_pop = pop + update_cover(counts, old, -1, rows, sizes, w)
        trial_pop += update_cover(counts, new, 1, rows, sizes, w)
        det, bridge = inspect(n, active, proposed, u, v, dist, pairs, paths, adj, scratch)
        trial = energy(trial_length, trial_pop, det, bridge, price, goal, stretch, cut)
        if trial <= cost or np.random.random() < math.exp((cost - trial) / temperature):
            length, pop, count, cost = trial_length, trial_pop, proposed, trial
            if old >= 0:
                present[old] = False
            if new >= 0:
                present[new] = True
            if trial < best:
                best = trial
                answer = active[:count].copy()
        else:
            update_cover(counts, new, -1, rows, sizes, w)
            update_cover(counts, old, 1, rows, sizes, w)
            if remove:
                active[slot] = old

    out = np.empty((len(answer), 2), np.int32)
    for i in range(len(answer)):
        out[i, 0], out[i, 1] = u[answer[i]], v[answer[i]]
    return out


@njit
def update_nearest(x, nodes, a, b, edge, best, px, py, source, w):
    """Update the nearest point on the railway for each still unserved cell."""
    gain = 0.
    ax, ay = nodes[a, 0], nodes[a, 1]
    bx, by = nodes[b, 0], nodes[b, 1]
    for i in range(len(x)):
        if best[i] <= RADIUS**2:
            continue
        d2, rx, ry, _ = project(x[i, 0], x[i, 1], ax, ay, bx, by)
        if d2 < best[i]:
            best[i], px[i], py[i], source[i] = d2, rx, ry, edge
            if d2 <= RADIUS**2:
                gain += w[i]
    return gain


@njit
def extend(p, edges, x, w, goal, neighbors, offsets):
    """Grow a feeder only when it serves additional residents."""
    n, m, k = len(p), len(edges), len(x)
    nodes = np.empty((n + 2*k, 2))
    nodes[:n] = p
    links = np.empty((m + 2*k, 2), np.int32)
    links[:m] = edges
    best = np.full(k, 1.e8)
    px = np.empty(k)
    py = np.empty(k)
    source = np.empty(k, np.int32)
    cap = np.empty(k)
    pop = 0.
    for j in range(m):
        a, b = links[j]
        pop += update_nearest(x, nodes, a, b, j, best, px, py, source, w)

    while pop < goal and n < len(nodes) - 1:
        ratio, chosen = 0., -1
        xx, yy = 0., 0.
        # Try the shortest approach to each disk. The small overhead prices
        # additional branches and keeps tiny hops from dominating the ranking.
        for i in range(k):
            if best[i] <= RADIUS**2:
                continue
            d = math.sqrt(best[i])
            tx = x[i, 0] + (px[i] - x[i, 0]) * (RADIUS - 1.e-7) / d
            ty = x[i, 1] + (py[i] - x[i, 1]) * (RADIUS - 1.e-7) / d
            gain = bound = 0.
            for h in range(offsets[i], offsets[i+1]):
                j = neighbors[h]
                if best[j] > RADIUS**2:
                    bound += w[j]
                    if (tx - x[j, 0])**2 + (ty - x[j, 1])**2 <= RADIUS**2:
                        gain += w[j]
            cap[i] = bound
            value = gain / (d - RADIUS + .018)
            if value > ratio:
                ratio, chosen, xx, yy = value, i, tx, ty
        if chosen < 0:
            break
        selected = source[chosen]
        ax, ay = px[chosen], py[chosen]

        # A shared endpoint can be at either intersection of two disks.
        # The mass inside a two-km neighborhood bounds the gain of a stop.
        for i in range(k):
            if best[i] <= RADIUS**2 or cap[i] < ratio * (math.sqrt(best[i]) - RADIUS + .018):
                continue
            e = source[i]
            a, b = links[e]
            for h in range(offsets[i], offsets[i+1]):
                j = neighbors[h]
                if i == j or best[j] <= RADIUS**2 or (j < i and source[i] == source[j]):
                    continue
                upper = min(cap[i], cap[j])
                if upper < ratio * (math.sqrt(max(best[i], best[j])) - RADIUS + .018):
                    continue
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                length2 = dx*dx + dy*dy
                if length2 == 0. or length2 >= 4. * (RADIUS - 1.e-6)**2:
                    continue
                t = math.sqrt((RADIUS - 1.e-6)**2 / length2 - .25)
                for side in (-t, t):
                    tx = x[i, 0] + .5*dx + side*dy
                    ty = x[i, 1] + .5*dy - side*dx
                    if abs(tx) > 30 or abs(ty) > 30:
                        continue
                    d2, fx, fy, _ = project(tx, ty, nodes[a, 0], nodes[a, 1],
                                            nodes[b, 0], nodes[b, 1])
                    cost = math.sqrt(d2) + .018
                    if upper < ratio * cost:
                        continue
                    value = 0.
                    for s in range(offsets[i], offsets[i+1]):
                        q = neighbors[s]
                        if (best[q] > RADIUS**2 and
                                (tx - x[q, 0])**2 + (ty - x[q, 1])**2 <= RADIUS**2):
                            value += w[q]
                    if value > ratio * cost:
                        ratio, xx, yy, ax, ay, selected = value / cost, tx, ty, fx, fy, e

        j = selected
        a, b = links[j]
        if (ax - nodes[a, 0])**2 + (ay - nodes[a, 1])**2 < 1.e-14:
            root = a
        elif (ax - nodes[b, 0])**2 + (ay - nodes[b, 1])**2 < 1.e-14:
            root = b
        else:
            # A connection in the middle of a track needs an explicit junction.
            root = n
            nodes[n, 0], nodes[n, 1] = ax, ay
            n += 1
            links[j, 1] = root
            links[m, 0], links[m, 1] = root, b
            for i in range(k):
                if source[i] == j and best[i] > RADIUS**2:
                    if (px[i]-ax)*(nodes[b, 0]-ax) + (py[i]-ay)*(nodes[b, 1]-ay) > 0:
                        source[i] = m
            m += 1
        nodes[n, 0], nodes[n, 1] = xx, yy
        links[m, 0], links[m, 1] = root, n
        pop += update_nearest(x, nodes, root, n, m, best, px, py, source, w)
        n += 1
        m += 1
    return nodes[:n], links[:m]


@njit
def assign_points(x, xy, edges):
    """Find the nearest segment and position for cells near the network."""
    k = len(x)
    choice = np.full(k, -1, np.int32)
    param = np.empty(k)
    dist = np.full(k, 1.e9)
    for j in range(len(edges)):
        a, b = edges[j, 0], edges[j, 1]
        ax, ay, bx, by = xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1]
        lo, hi = min(ax, bx) - 1.01, max(ax, bx) + 1.01
        bottom, top = min(ay, by) - 1.01, max(ay, by) + 1.01
        for i in range(k):
            q, r = x[i, 0], x[i, 1]
            if q < lo or q > hi or r < bottom or r > top:
                continue
            d, _, _, t = project(q, r, ax, ay, bx, by)
            if d < dist[i]:
                dist[i], choice[i], param[i] = d, j, t
    return choice, param, dist


@njit
def tighten(xy, edges, anchors, fixed, start, weights):
    """Primal-dual minimization of weighted length at fixed contact order.

    Each link carries a dual vector whose norm cannot exceed its price.
    Each population contact slides inside a disk. Peaks stay exactly fixed.
    Free junctions can move anywhere in the box.
    """
    m, n = len(edges), len(xy)
    flow = np.zeros((m, 2))
    grad = np.zeros_like(xy)
    extrap = xy.copy()
    step = np.zeros(n)
    for e in range(m):
        a, b = edges[e, 0], edges[e, 1]
        step[a] += 1
        step[b] += 1
    for i in range(n):
        step[i] = .63 / max(1., step[i])

    for _ in range(ROUNDS):
        grad[:, :] = 0.
        for e in range(m):
            a, b = edges[e, 0], edges[e, 1]
            dx = flow[e, 0] + .77 * (extrap[a, 0] - extrap[b, 0])
            dy = flow[e, 1] + .77 * (extrap[a, 1] - extrap[b, 1])
            norm = math.sqrt(dx*dx + dy*dy)
            if norm > weights[e]:
                s = weights[e] / norm
                dx *= s
                dy *= s
            flow[e, 0], flow[e, 1] = dx, dy
            grad[a, 0] += dx
            grad[a, 1] += dy
            grad[b, 0] -= dx
            grad[b, 1] -= dy
        for i in range(fixed, n):
            u = xy[i, 0] - step[i] * grad[i, 0]
            v = xy[i, 1] - step[i] * grad[i, 1]
            if i >= start and anchors[i-start, 0] < 100:
                ax, ay = anchors[i-start, 0], anchors[i-start, 1]
                dx, dy = u - ax, v - ay
                norm = math.sqrt(dx*dx + dy*dy)
                if norm > DISK:
                    u = ax + dx * (DISK / norm)
                    v = ay + dy * (DISK / norm)
            u = max(-30., min(30., u))
            v = max(-30., min(30., v))
            extrap[i, 0], extrap[i, 1] = 2*u - xy[i, 0], 2*v - xy[i, 1]
            xy[i, 0], xy[i, 1] = u, v
    return grad[start:].copy()


def core_mask(n, edges, fixed):
    """Peel tree branches that do not contain any peak."""
    neighbors = [[] for _ in range(n)]
    for k, (a, b) in enumerate(edges):
        neighbors[a].append(k)
        neighbors[b].append(k)
    degree = list(map(len, neighbors))
    queue = [i for i in range(fixed, n) if degree[i] == 1]
    keep = np.ones(len(edges), dtype=bool)
    for i in queue:
        for k in neighbors[i]:
            if keep[k]:
                keep[k] = False
                a, b = edges[k]
                j = a + b - i
                degree[j] -= 1
                if j >= fixed and degree[j] == 1:
                    queue.append(j)
    return keep


def simplify(xy, edges, fixed, tolerance=.0004):
    """Replace almost straight polylines with chords, keeping all junctions."""
    graph = [[] for _ in xy]
    for k, (a, b) in enumerate(edges.tolist()):
        graph[a].append((k, b))
        graph[b].append((k, a))
    visited = [False] * len(edges)
    paths = []
    for i, incident in enumerate(graph):
        if len(incident) == 2 and i >= fixed:
            continue
        for k, j in incident:
            if visited[k]:
                continue
            path = [i, j]
            visited[k] = True
            while j >= fixed and len(graph[j]) == 2:
                k, j = graph[j][int(graph[j][0][0] == k)]
                visited[k] = True
                path.append(j)
            paths.append(path)

    out = []
    used = set()
    coords = xy.tolist()
    for path in paths:
        todo = [(0, len(path)-1)]
        while todo:
            left, right = todo.pop()
            a, b = path[left], path[right]
            key = min(a, b), max(a, b)
            u, v = coords[a]
            s, t = coords[b]
            error, mid = tolerance**2, -1
            for i in range(left+1, right):
                q, r = coords[path[i]]
                d2 = project(q, r, u, v, s, t)[0]
                if d2 > error:
                    error, mid = d2, i
            if mid < 0 and right > left+1 and (a == b or key in used):
                mid = (left+right) // 2
            if mid >= 0:
                todo.append((mid, right))
                todo.append((left, mid))
            elif a != b and key not in used:
                out.append(key)
                used.add(key)
    ids, rev = np.unique(np.asarray(out, dtype=np.int32), return_inverse=True)
    return xy[ids], np.ascontiguousarray(rev.reshape(-1, 2), np.int32)


def compact(xy, edges, fixed, tol=.002):
    """Merge only connected, nearly coincident vertices. Keep peak indices."""
    groups = [[i] for i in range(len(xy))]
    parents = np.arange(len(xy))
    for a, b in edges:
        s, t = parents[a], parents[b]
        if s == t:
            continue
        if t < s:
            t, s = s, t
        if t < fixed:
            continue
        q = xy[s]
        if abs(q[0] - xy[t, 0]) > tol or abs(q[1] - xy[t, 1]) > tol:
            continue
        if all(math.dist(q, xy[j]) <= tol for j in groups[t]):
            parents[groups[t]] = s
            groups[s] += groups[t]
            groups[t] = []
    used, remap = np.unique(parents, return_inverse=True)
    con = np.sort(remap[edges], axis=1)
    con = np.unique(con[con[:, 0] != con[:, 1]], axis=0)
    return simplify(xy[used], con, fixed)


def relax(xy, edges, x, w, fixed, release=0.):
    """Insert one movable contact per served cell and shorten the network."""
    choice, param, dist = assign_points(x, xy, edges)
    ids = np.where(dist <= RADIUS**2 + 1.e-11)[0]
    ids = ids[np.lexsort((param[ids], choice[ids]))]
    begin = len(xy)
    expanded = np.empty((begin + len(ids), 2))
    expanded[:begin] = xy
    # Peak-to-peak routes are more expensive to bend than dead-end feeders.
    costs = 1 + TRUNK_PREMIUM * core_mask(begin, edges, fixed)
    out = np.empty((len(edges) + len(ids), 2), np.int32)
    weights = np.empty(len(out))
    cur = 0
    for e, (a, b) in enumerate(edges):
        prev = a
        while cur < len(ids) and choice[ids[cur]] == e:
            t = param[ids[cur]]
            expanded[begin+cur] = xy[a] + t * (xy[b] - xy[a])
            out[e+cur] = prev, begin+cur
            weights[e+cur] = costs[e]
            prev = begin+cur
            cur += 1
        out[e+cur] = prev, b
        weights[e+cur] = costs[e]
    anchors = x[ids]
    grad = tighten(expanded, out, anchors, fixed, begin, weights)
    if release > 0:
        # A large dual force suggests a costly detour. Temporarily release
        # a limited population share, then restore reach with new feeders.
        force = np.linalg.norm(grad, axis=1)
        order = np.argsort(-force**1.45 / (w[ids] + 1.e-11), kind="stable")
        drop = order[(np.cumsum(w[ids[order]]) < release) & (force[order] > .05)]
        anchors[drop, 0] = 200.  # Sentinel outside the valid coordinate range.
        tighten(expanded, out, anchors, fixed, begin, weights)
    return compact(expanded, out, fixed)


def prune_trees(xy, edges, n, x, w, budget):
    """Replace expensive feeder subtrees, estimated by assigned population."""
    selected, _, dist = assign_points(x, xy, edges)
    valid = dist <= RADIUS**2 + 1.e-11
    load = np.bincount(selected[valid], weights=w[valid], minlength=len(edges))
    length = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    incident = [[] for _ in xy]
    for h, (a, b) in enumerate(edges.tolist()):
        incident[a].append((h, b))
        incident[b].append((h, a))
    degree = list(map(len, incident))
    parent = np.full(len(xy), -1, np.int32)
    edge = np.full(len(xy), -1, np.int32)
    service = np.zeros(len(xy))
    cost = np.zeros(len(xy))
    leaves = [i for i in range(n, len(xy)) if degree[i] == 1]
    for i in leaves:
        h, j = next((h, j) for h, j in incident[i] if degree[j] > 0)
        degree[i] = 0
        degree[j] -= 1
        parent[i] = j
        edge[i] = h
        service[i] += load[h]
        cost[i] += length[h]
        service[j] += service[i]
        cost[j] += cost[i]
        if j >= n and degree[j] == 1:
            leaves.append(j)

    # Mark ancestors and descendants so no branch is charged twice.
    removed = np.zeros(len(xy), bool)
    blocked = np.zeros(len(xy), bool)
    for i in sorted(leaves, key=lambda i: -cost[i] / (service[i] + .00009)):
        if blocked[i] or service[i] > budget:
            continue
        queue = [i]
        for j in queue:
            removed[j] = True
            queue.extend(k for _, k in incident[j] if parent[k] == j)
            blocked[j] = True
        budget -= service[i]
        while parent[i] != -1:
            i = parent[i]
            blocked[i] = True
    keep = np.ones(len(edges), bool)
    keep[edge[removed]] = False
    return simplify(xy, edges[keep], n)


def split_junctions(p, edges):
    """Allow a pair of lines that meet at a sharp angle to share a Y junction."""
    links = edges.tolist()
    pts = p.tolist()
    for i in range(len(p)):
        inc = [(k, a+b-i) for k, (a, b) in enumerate(links) if a == i or b == i]
        if len(inc) < 3:
            continue
        best = (-.46, -1, -1)
        for j, (h, a) in enumerate(inc):
            for k, b in inc[:j]:
                u, v = p[i] - pts[a], p[i] - pts[b]
                cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
                if cosine > best[0]:
                    best = cosine, h, k
        if best[1] >= 0:
            for k in best[1:]:
                links[k][links[k].index(i)] = len(pts)
            links.append([i, len(pts)])
            pts.append(pts[i])
    return np.asarray(pts), np.asarray(links, np.int32)


def rank_network(xy, edges, n, direct, pairs, stretch, cut):
    """Reroute the full designs before choosing the shortest safe candidate."""
    lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    length = lengths.sum()
    keep = core_mask(len(xy), edges, n)
    a, b = edges[keep].T
    adj = coo_matrix((lengths[keep], (a, b)), shape=(len(xy),)*2).tocsr()
    route = dijkstra(adj, directed=False, indices=np.arange(n))[:, :n]
    uniform = np.tril(route / (direct + np.eye(n)), -1).sum() * 2 / (n * (n-1))
    weighted = (pairs * np.tril(route, -1)).sum()
    detour = max(weighted, uniform - .008)
    g = nx.Graph()
    g.add_edges_from(edges[keep].tolist())
    risk = sum(math.dist(xy[u], xy[v]) for u, v in nx.bridges(g)) / length
    return length * (1 + 2. * max(0., detour - stretch - .05)
                     + 2. * max(0., risk - cut - .008))


def unit(value):
    return np.clip(value, 0., 1.)


def targets(p, x, w, total, cell):
    """Estimate reach, detour and exposure goals without the reference railway.

    The continuous thresholds approximate all three service requirements.
    The main uncertainty is how extensively the existing railway serves a
    particular population pattern.
    """
    distances = cdist(p, x)
    local = (distances <= 2.) @ w * total
    weak = np.mean(1 / (1 + (local / 18_000.)**3))
    millions = total / 1.e6
    small = unit((4.5 - millions) / 1.5)
    large = unit((millions - 5.) / 4.)

    # Estimate how much of the population fits into a plausible service area.
    order = np.sort(w)[::-1]
    capacity = max(1, int((220 + 75*millions) / cell))
    head = order[:capacity].sum()
    footprint = cell * np.searchsorted(np.cumsum(order), .75)
    radial = np.linalg.norm(x, axis=1)
    central = w[radial <= 6.].sum()
    compactness = w[radial <= 20.].sum()
    dense = unit(1 - 5*weak) * unit((compactness - .55) / .19)
    packed = unit((480. - footprint) / 200.) * unit((millions - 3.) / 1.5)
    goal = np.clip(head, .63, .751 - .042*small)
    goal += max(.084*dense*large, .048*packed)

    # Require both a population shift and a footprint shift before treating
    # the main station as peripheral. A fourth root limits the effect of
    # high outliers while giving almost empty cells very little influence.
    occupied = np.sqrt(np.sqrt(w))
    shift = min(np.linalg.norm(w @ x), np.linalg.norm((occupied @ x) / occupied.sum()))
    offset = unit((shift - 6.8) / 4.8)
    nearest = distances.min(axis=0)
    close = w[nearest <= 2.].sum()
    concentrated = w[nearest <= 4.].sum()
    pockets = unit((w[nearest <= 1.].sum() - .16) / .09)
    inner = unit((close - .54) / .07) * unit((central - .16) / .11)
    inner *= unit((head - .77) / .10)
    diffuse = unit((.65 - head) / .13) * unit((.25 - central) / .13)
    diffuse *= unit((6.5 - millions) / 1.8)
    goal = goal - .14*offset - .052*pockets*large*(1-inner) + .015*inner
    goal = max(.62 - .085*diffuse, goal - .10*diffuse, min(.94, close + .045))

    # Concentrations of strong peaks favor a well protected, direct core.
    # A sparse periphery can use more radial branches.
    clustered = np.clip((concentrated - .74) / .115, .10, 1.)
    scattered = unit((.80 - compactness) / .20) * unit((.80 - concentrated) / .10)
    regional = small * np.clip((close - .35)*1.25, 0., .25)
    bridge = np.clip(max(.56*(weak-.112), regional), 0., .12 + .12*small) * clustered
    extra = max(.14*offset, .06*pockets, .1*scattered*unit(weak*2), .085*diffuse)
    stretch = 1.31 + .20*max(weak, regional*2)*(.6 + .4*clustered)
    stretch += .12*offset + .022*pockets + .026*diffuse
    cut = min(.204, bridge + extra)

    # A long, off-center settlement can be served by a radial corridor.
    # Use population-weighted principal axes so the orientation is immaterial.
    centered = x - w @ x
    minor, major = np.linalg.eigvalsh(centered.T @ (centered * w[:, None]))
    aspect = math.sqrt(major / max(minor, 1.e-8))
    corridor = max(unit((aspect - 1.36) / .25), offset)
    corridor *= unit((.79 - compactness) / .16) * unit((millions - 4.) / 3.)
    corridor *= unit((.80 - close) / .16)
    corridor = unit((corridor - .15) / .85)
    goal -= min(.115*corridor, max(0., goal - .555))
    return goal, stretch + .115*corridor, min(.245, cut + .17*corridor)


def solve(city):
    p = np.array(city["peaks"], float).reshape(-1, 2)
    data = np.asarray(city["people"], float)
    x = np.ascontiguousarray(data[:, :2])
    total = data[:, 2].sum()
    w = data[:, 2] / total
    n = len(p)
    direct = cdist(p, p)

    # No station mask is visible. Connect every peak and weight the denser
    # ones slightly more when proposing moves. Recheck uniform detour later.
    weights = np.linspace(1., .6, n)
    pairs = np.outer(weights, weights)
    pairs /= np.tril(pairs, -1).sum()
    pairs /= direct + np.eye(n)
    initial = minimum_spanning_tree(direct).toarray() > 0
    near = np.argsort(direct, axis=1, kind="stable")
    initial[np.arange(n)[:, None], near[:, 1:4]] = True
    initial = initial | initial.T

    # The raster has roughly 0.927 km north-south spacing. Estimate its
    # east-west spacing from adjacent cells in the input.
    tree = cKDTree(x)
    cell = np.median(tree.query(x, k=2)[0][:, 1]) * .927
    area = cell / (w @ w)
    goal, stretch, cut = targets(p, x, w, total, cell)
    fixed = cKDTree(p).query(x)[0] <= RADIUS
    free_x, free_w = x[~fixed], w[~fixed]
    neighbors = tree.query_ball_point(x, 2., return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(row) for row in neighbors])]
    ids = np.array([i for row in neighbors for i in row], np.int32)

    def refill(xy, edges):
        xy, edges = extend(xy, edges, x, w, goal, ids, offsets)
        return relax(xy, edges, free_x, free_w, n)

    def revise(xy, edges, prune, release):
        if prune > 0:
            xy, edges = prune_trees(xy, edges, n, free_x, free_w, prune)
        xy, edges = relax(xy, edges, free_x, free_w, n, release)
        return refill(xy, edges)

    def rank(xy, edges):
        return rank_network(xy, edges, n, direct, pairs, stretch, cut)

    # Vary the trade-offs of the initial search. All candidates are compared
    # at the same targets after geometric optimization.
    variations = ((.72, .018, .90), (1.25, .008, .83), (1., .028, .94), (.85, -.008, .82))
    best = np.inf
    for k in range(STARTS):
        scale, delta, protection = (1., 0., 1.) if k < 3 else variations[k % len(variations)]
        edges = backbone(p, free_x, free_w, direct, pairs, initial, SEED+k,
                         area * (.25 * scale), goal - w[fixed].sum(),
                         stretch + delta, cut * protection)
        xy, edges = refill(*split_junctions(p, edges))
        cost = rank(xy, edges)
        if cost < best:
            best, best_xy, best_edges = cost, xy, edges
        xy, edges = revise(xy, edges, .075, .055)
        cost = rank(xy, edges)
        if cost < best:
            best, best_xy, best_edges = cost, xy, edges

    # Shrink the replacement budget on later passes. Keep the incumbent
    # even when temporarily moving through a more expensive design.
    xy, edges = best_xy, best_edges
    for t in range(7):
        budget = .075 / (1 + t*.5) if t % 2 else 0.
        xy, edges = revise(xy, edges, budget, .055 / (1 + t*.4))
        cost = rank(xy, edges)
        if cost < best:
            best, best_xy, best_edges = cost, xy, edges
    return {"nodes": best_xy.tolist(), "links": best_edges.tolist(), "peaks": list(range(n))}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as source:
        city = json.load(source)
    result = solve(city)
    with open(sys.argv[2], "w", encoding="utf8") as output:
        json.dump(result, output, allow_nan=False)
