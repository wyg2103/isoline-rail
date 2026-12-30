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
def inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch, confidence):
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
                    bridges += dist[i, j] * (confidence[i] if degree[i] == 1 else 1.)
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
def backbone(p, rows, sizes, w, dist, pairs, initial, seed, price, goal, stretch, cut, confidence, steps, relocate):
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
    counts = np.zeros(len(w), np.int32)
    pop = 0.
    for k in range(count):
        pop += update_cover(counts, active[k], 1, rows, sizes, w)
    det, exposed = inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch, confidence)
    cost = energy(length, pop, det, exposed, price, goal, stretch, cut)
    best = cost
    answer = active[:count].copy()
    exchange = .23
    slots = np.empty(3, np.int32)
    removed = np.empty(3, np.int32)
    added = np.empty(3, np.int32)

    for step in range(steps):
        temperature = 2.6 * math.exp(-4.6 * (step / steps))
        mode = np.random.random()
        if relocate and mode < .22:
            # Move a peak between two different spans, or exchange an
            # intermediate stop and a dead end. This changes two or three
            # links at once without a disconnected intermediate state.
            q = np.random.randint(n)
            degree = 0
            for h in range(count):
                e = active[h]
                if u[e] == q or v[e] == q:
                    if degree >= 2:
                        degree = 3
                        break
                    slots[degree] = h
                    removed[degree] = e
                    degree += 1
            if degree != 1 and degree != 2:
                continue
            a = u[removed[0]] + v[removed[0]] - q
            c = near[q, 1 + np.random.randint(min(n-1, 8))]
            if present[index[q, c]]:
                continue
            added[0] = index[q, c]
            if degree == 2:
                b = u[removed[1]] + v[removed[1]] - q
                if present[index[a, b]]:
                    continue
                added[1] = index[a, b]
            size = degree
            if degree == 1 or np.random.random() < .65:
                options = 0
                for h in range(count):
                    e = active[h]
                    if u[e] != c and v[e] != c:
                        continue
                    d = u[e] + v[e] - c
                    if d == q or present[index[q, d]]:
                        continue
                    options += 1
                    if np.random.randint(options) == 0:
                        slots[size], removed[size], added[size] = h, e, index[q, d]
                if options == 0:
                    continue
                size += 1
            trial_length = length
            for t in range(size):
                old, new = removed[t], added[t]
                trial_length += dist[u[new], v[new]] - dist[u[old], v[old]]
            if trial_length > length + 3. + 5. * temperature:
                continue
            trial_pop = pop
            for t in range(size):
                active[slots[t]] = added[t]
                trial_pop += update_cover(counts, removed[t], -1, rows, sizes, w)
                trial_pop += update_cover(counts, added[t], 1, rows, sizes, w)
            det, bridge = inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch, confidence)
            trial = energy(trial_length, trial_pop, det, bridge, price, goal, stretch, cut)
            if trial <= cost or np.random.random() < math.exp((cost - trial) / temperature):
                length, pop, cost = trial_length, trial_pop, trial
                for t in range(size):
                    present[removed[t]], present[added[t]] = False, True
                if trial < best:
                    best = trial
                    answer = active[:count].copy()
            else:
                for t in range(size):
                    update_cover(counts, added[t], -1, rows, sizes, w)
                    update_cover(counts, removed[t], 1, rows, sizes, w)
                    active[slots[t]] = removed[t]
            continue
        if relocate:
            mode = (mode - .22) / .78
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
            det, bridge = inspect(n, active, count, u, v, dist, pairs, paths, adj, scratch, confidence)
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
        det, bridge = inspect(n, active, proposed, u, v, dist, pairs, paths, adj, scratch, confidence)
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
def assign_points(x, xy, edges, margin=1.01):
    """Find the nearest segment and position for cells near the network."""
    k = len(x)
    choice = np.full(k, -1, np.int32)
    param = np.zeros(k)
    dist = np.full(k, 1.e9)
    for j in range(len(edges)):
        a, b = edges[j, 0], edges[j, 1]
        ax, ay, bx, by = xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1]
        lo, hi = min(ax, bx) - margin, max(ax, bx) + margin
        bottom, top = min(ay, by) - margin, max(ay, by) + margin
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


@njit
def record_span(xy, a, b, x, index, hits, size):
    ax, ay = xy[a]
    bx, by = xy[b]
    left, right = min(ax, bx) - RADIUS, max(ax, bx) + RADIUS
    bottom, top = min(ay, by) - RADIUS, max(ay, by) + RADIUS
    n = 0
    for i in range(len(x)):
        q, r = x[i, 0], x[i, 1]
        if left <= q <= right and bottom <= r <= top:
            if project(q, r, ax, ay, bx, by)[0] <= RADIUS**2:
                hits[index, n] = i
                n += 1
    size[index] = n
    return math.hypot(ax - bx, ay - by)


@njit
def shortcut(xy, edges, fixed, x, w, floor):
    """Remove leaves or straighten bends with the least lost reach per km.

    A cell can move to a different span or be newly served by a chord.
    Update overlap counts for the actual edge exchange, including both effects.
    """
    m, n = len(edges), len(xy)
    links = edges.copy()
    degree = np.zeros(n, np.int32)
    counts = np.zeros(len(x), np.int32)
    hits = np.empty((m + n, len(x)), np.int32)
    size = np.zeros(m + n, np.int32)
    lengths = np.zeros(m + n)
    alive = np.ones(m, np.bool_)
    dirty = np.ones(n, np.bool_)
    pop = 0.
    for j in range(m):
        a, b = links[j]
        degree[a] += 1
        degree[b] += 1
        lengths[j] = record_span(xy, a, b, x, j, hits, size)
        pop += update_cover(counts, j, 1, hits, size, w)

    adj = np.empty((n, degree.max()), np.int32)
    degree[:] = 0
    for j in range(m):
        for pos in range(2):
            a = links[j, pos]
            adj[a, degree[a]] = j
            degree[a] += 1
    saved = np.zeros(n)
    while True:
        best, chosen, gain = 0., -1, 0.
        for i in range(fixed, n):
            if degree[i] != 1 and degree[i] != 2:
                continue
            first = adj[i, 0]
            second = adj[i, 1] if degree[i] == 2 else -1
            chord = m + i if degree[i] == 2 else -1
            if dirty[i]:
                dirty[i] = False
                saved[i] = lengths[first]
                if second >= 0:
                    a = links[first, 0] + links[first, 1] - i
                    b = links[second, 0] + links[second, 1] - i
                    lengths[chord] = record_span(xy, a, b, x, chord, hits, size)
                    saved[i] += lengths[second] - lengths[chord]
            if saved[i] < .0001:
                continue
            delta = update_cover(counts, first, -1, hits, size, w)
            delta += update_cover(counts, second, -1, hits, size, w)
            delta += update_cover(counts, chord, 1, hits, size, w)
            update_cover(counts, chord, -1, hits, size, w)
            update_cover(counts, first, 1, hits, size, w)
            update_cover(counts, second, 1, hits, size, w)
            quality = saved[i] / (max(0., -delta) + 2.e-6)
            if quality > best and pop + delta >= floor:
                best, chosen, gain = quality, i, delta
        if chosen < 0:
            break

        i = chosen
        first = adj[i, 0]
        a = links[first, 0] + links[first, 1] - i
        if degree[i] == 2:
            # A previous shortcut on another side of a loop can have
            # introduced this same chord without touching this vertex.
            second = adj[i, 1]
            b = links[second, 0] + links[second, 1] - i
            for pos in range(degree[a]):
                k = adj[a, pos]
                if links[k, 0] + links[k, 1] == a + b:
                    saved[i] = -1.
            if saved[i] < 0.:
                continue
        pop += gain
        update_cover(counts, first, -1, hits, size, w)
        if degree[i] == 1:
            alive[first] = False
            for pos in range(degree[a]):
                if adj[a, pos] == first:
                    adj[a, pos] = adj[a, degree[a] - 1]
                    break
            degree[a] -= 1
        else:
            second = adj[i, 1]
            b = links[second, 0] + links[second, 1] - i
            update_cover(counts, second, -1, hits, size, w)
            alive[second] = False
            chord = m + i
            links[first, 0], links[first, 1] = a, b
            size[first], lengths[first] = size[chord], lengths[chord]
            hits[first, :size[first]] = hits[chord, :size[first]]
            update_cover(counts, first, 1, hits, size, w)
            for pos in range(degree[b]):
                if adj[b, pos] == second:
                    adj[b, pos] = first
                    break
            dirty[b] = True
        dirty[a] = True
        degree[i] = 0
    return links[alive]


def bend_contacts(xy, edges, choice, param, dist, served, w, target, price):
    """Add residents cheaply reached by bending an interior span."""
    gap = target - w[served].sum()
    if gap <= 0.:
        return None
    extra = np.flatnonzero(~served & (dist < 1.90**2) & (param > .01) & (param < .99))
    if len(extra) == 0:
        return None
    slots = choice[extra]
    a, b = edges[slots].T
    length = np.linalg.norm(xy[a] - xy[b], axis=1)
    left = length * param[extra]
    h = np.sqrt(dist[extra]) - DISK
    # Cost of touching the disk and returning to the original span.
    cost = np.hypot(left, h) + np.hypot(length - left, h) - length
    effort = (cost + .009 + .045*h) / (w[extra] + 1.e-12)
    order = np.argsort(effort, kind="stable")
    touched = np.zeros(len(edges), bool)
    add = []
    for ix in order:
        if effort[ix] > price:
            break
        if touched[slots[ix]] or cost[ix] > .73 * h[ix]:
            continue
        j = extra[ix]
        touched[slots[ix]] = True
        add.append(j)
        gap -= w[j]
        if gap <= 0.:
            break
    return add


def relax(xy, edges, x, w, fixed, release=0., bend=0., target=0.):
    """Insert one movable contact per served cell and shorten the network."""
    choice, param, dist = assign_points(x, xy, edges, 1.91 if bend else 1.01)
    served = dist <= RADIUS**2 + 1.e-11
    if bend:
        add = bend_contacts(xy, edges, choice, param, dist, served, w, target, bend)
        if not add:
            return xy, edges
        served[add] = True
    ids = np.flatnonzero(served)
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


def rank_network(xy, edges, n, direct, pairs, stretch, cut, confidence):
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
    # A weak outer terminal may be outside the real station catchment.
    # Only discount a single peak on a dead end. Multi-peak branches keep
    # their full risk and the total discount is capped.
    discount = 0.
    if n > 2:
        for i in range(n):
            if g.degree(i) != 1 or confidence[i] == 1.:
                continue
            prev, cur = i, next(iter(g[i]))
            path = math.dist(xy[prev], xy[cur])
            while cur >= n and g.degree(cur) == 2:
                nb = next(j for j in g[cur] if j != prev)
                prev, cur = cur, nb
                path += math.dist(xy[prev], xy[cur])
            discount += (1. - confidence[i]) * path
    risk -= min(.052, discount / length)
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
    dense = unit(1 - 5*weak) * unit((compactness - .60) / .15)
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
    # A centered region with substantial population outside the main
    # catchment may have a rail system linking several satellite towns.
    # Protect long connecting routes and reserve a wider coverage margin.
    satellites = unit((.75 - compactness) / .10) * unit((5. - millions) / 1.25)
    satellites *= unit((5. - shift) / 2.5)
    # When population changes sharply from cell to cell, moderate the
    # coverage target for fragmented settlements with separated peaks.
    rough = 0.
    if len(x) >= 5:
        near = cKDTree(x).query(x, k=5)[1][:, 1:]
        levels = np.log1p(w * total)
        rough = np.mean(np.abs(levels[:, None] - levels[near]), axis=1) @ w
    goal = max(goal, .52 + .135*satellites*unit((.71 - rough) / .18))
    cut = min(.245 - .21*satellites, cut + .17*corridor)
    # Keep dense conurbations connected even when the supplied station
    # lies on the periphery. Reach can still be high along the main axis.
    metropolis = unit((millions - 7.) / 4.5) * unit((concentrated - .875) / .075)
    metropolis *= unit((close - .45) / .11) * unit((.29 - weak) / .15)
    # A large share of the population in a single six-kilometre border
    # strip suggests a second urban core that extends beyond the window.
    # Avoid mistaking a clipped conurbation for a low-demand corridor.
    side = max(w[sign*x[:, axis] > 24.].sum()
               for axis in (0, 1) for sign in (-1., 1.))
    adjacent = unit((side - .12) / .10) * unit(side*millions - 1.)
    metropolis = max(metropolis, adjacent)
    goal = max(goal, .52 + .235*metropolis)
    stretch = min(stretch + .115*corridor, 1.60 - .22*metropolis)
    cut = min(cut, .25 - .22*metropolis)
    # If many outer peaks are weak, a dense center on its own does not
    # imply uniformly high coverage of the whole region.
    outskirts = unit((weak - .13) / .16) * unit((.96 - concentrated) / .08)
    goal = min(goal, max(.90 - .175*outskirts, close + .045))
    # Dense, populated regions have more scope for alternative routes.
    redundancy = unit((millions - 7.) / 6.) * unit((.075 - weak) / .045)
    redundancy *= unit((compactness - .53) / .12)
    cut = min(cut, .245*(1. - redundancy))
    fragmented = unit((rough - .62) / .18) * unit((.73 - close) / .15)
    goal -= min(.078*fragmented, max(0., goal - max(.525, close + .025)))
    stretch += .046 * fragmented
    # Lower overall demand tends to increase the share of places away
    # from the center. Prefer a shorter loop when its detour is still safe.
    stretch += .035 * unit((5.6 - millions) / 2.6) * unit((.7 - close) / .15)
    return goal, stretch, cut


# Final topology search
@njit
def bypass(xy, routes, uniform, pairs, target):
    """Measure all peak-to-peak trips improved by one short new connection."""
    n, m = routes.shape
    direct = 0.
    weighted = 0.
    for i in range(n):
        for j in range(i):
            direct += uniform[i, j] * routes[i, j]
            weighted += pairs[i, j] * routes[i, j]
    base = max(direct, weighted) - target
    if base <= .001:
        return -1, -1
    best, a, b = .003, -1, -1
    for u in range(m):
        for v in range(u):
            length = math.hypot(xy[u, 0]-xy[v, 0], xy[u, 1]-xy[v, 1])
            if length < .001 or length > min(8., base/best):
                continue
            possible = False
            for i in range(n):
                if abs(routes[i, u]-routes[i, v]) > length + .25:
                    possible = True
                    break
            if not possible:
                continue
            saved, gain = 0., 0.
            for i in range(n):
                for j in range(i):
                    first = routes[i, u]+routes[j, v]
                    second = routes[j, u]+routes[i, v]
                    delta = routes[i, j] - length - min(first, second)
                    if delta > 0.:
                        saved += uniform[i, j] * delta
                        gain += pairs[i, j] * delta
            excess = max(0., max(direct-saved, weighted-gain)-target)
            value = (base-excess)/(length+.36)
            if value > best:
                best, a, b = value, u, v
    return a, b


def polish(xy, edges, n, direct, pairs, stretch, cut):
    """Protect directness once the geometry is fixed."""
    uniform = 2. / (n*(n-1)) / (direct + np.eye(n))
    # Most peaks need not have stations. Leave headroom for a subset of
    # trips with longer detours, even when outer branches are acceptable.
    target = max(stretch+.009, 1.384 + .17*cut)
    # Only add shortcuts here. Existing trips cannot get longer and no
    # previously protected peak can lose its alternative path.
    for _ in range(3):
        a, b = edges.T
        lengths = np.linalg.norm(xy[a] - xy[b], axis=1)
        graph = coo_matrix((lengths, (a, b)), shape=(len(xy),)*2).tocsr()
        routes = dijkstra(graph, directed=False, indices=np.arange(n))
        u, v = bypass(xy, routes, uniform, pairs, target)
        if u < 0:
            break
        edges = np.vstack((edges, np.array([[u, v]], np.int32)))
    return xy, edges


def initial_design(city, discount=.47, extra=20, finalists=4):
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
    # Use population rank, local mass and distance to the center as soft
    # evidence only. Connect every peak regardless of this prior.
    mass = (cdist(p, x) <= 2.) @ data[:, 2]
    outer = np.clip((np.linalg.norm(p, axis=1) - 5.) / 12., 0., 1.)
    sparse = 1. / (1. + (mass / 32_000.)**2)
    late = np.clip((np.linspace(0., 1., n) - .24) / .76, 0., 1.)
    confidence = 1. - discount*unit((cut - .04) / .11) * outer * late * (.52 + .48*sparse)
    fixed = cKDTree(p).query(x)[0] <= RADIUS
    free_x, free_w = x[~fixed], w[~fixed]
    neighbors = tree.query_ball_point(x, 2., return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(row) for row in neighbors])]
    ids = np.array([i for row in neighbors for i in row], np.int32)

    requested = goal - w[fixed].sum()

    def refill(xy, edges):
        for price in (.18, .34):
            xy, edges = relax(xy, edges, free_x, free_w, n, bend=area*price, target=requested)
        xy, edges = extend(xy, edges, x, w, goal, ids, offsets)
        return relax(xy, edges, free_x, free_w, n)

    def revise(xy, edges, prune, release):
        if prune > 0:
            xy, edges = prune_trees(xy, edges, n, free_x, free_w, prune)
        xy, edges = relax(xy, edges, free_x, free_w, n, release)
        return refill(xy, edges)

    def rank(xy, edges):
        return rank_network(xy, edges, n, direct, pairs, stretch, cut, confidence)

    # Vary the trade-offs of the initial search. All candidates are compared
    # at the same targets after geometric optimization.
    variations = ((.72, .018, .90), (1.25, .008, .83), (1., .028, .94), (.85, -.008, .82))
    def improve(xy, edges):
        best, best_xy, best_edges = rank(xy, edges), xy, edges
        for t in range(7):
            budget = .075 / (1 + t*.5) if t % 2 else 0.
            xy, edges = revise(xy, edges, budget, .055 / (1 + t*.4))
            cost = rank(xy, edges)
            if cost < best:
                best, best_xy, best_edges = cost, xy, edges

        # Alternate coverage-aware shortcuts with rebuilding the least costly
        # missing reach. A failed exchange never displaces the incumbent.
        for budget in (.052, .031, .018, .011, .006, .003, .001, 0.):
            short = shortcut(best_xy, best_edges, n, free_x, free_w, requested - budget)
            if len(short) == len(best_edges):
                continue
            xy, edges = simplify(best_xy, short, n)
            xy, edges = relax(xy, edges, free_x, free_w, n)
            xy, edges = refill(xy, edges)
            cost = rank(xy, edges)
            if cost < best:
                best, best_xy, best_edges = cost, xy, edges
        return best, best_xy, best_edges

    # Every start uses the same ordering of unordered peak pairs.
    u, v = np.tril_indices(n, -1)
    rows, sizes = catchments(p, free_x, u.astype(np.int32), v.astype(np.int32))
    candidates = []
    full = np.ones(n)
    for k in range(STARTS + extra):
        if k < STARTS:
            scale, delta, protection = (1., 0., 1.) if k < 3 else variations[k % len(variations)]
            discounting, steps, seed = full, STEPS, SEED+k
        elif k < 2*STARTS:
            j = k - STARTS
            scale, delta, protection = (1., 0., 1.) if j < 3 else variations[j % len(variations)]
            discounting, steps = confidence, STEPS
            if np.all(confidence == 1.):
                seed = SEED+k
                delta += .014
            else:
                seed = SEED+j
        else:
            j = k - 2*STARTS
            scale, delta, protection = (1., 0., 1.) if j < 3 else variations[j % len(variations)]
            discounting = full if j < 5 else confidence
            steps, seed = STEPS, SEED+j
        edges = backbone(p, rows, sizes, free_w, direct, pairs, initial, seed,
                         area * (.25 * scale), requested,
                         stretch + delta, cut * protection, discounting, steps, k >= 2*STARTS)
        xy, edges = refill(*split_junctions(p, edges))
        cost = rank(xy, edges)
        revised = revise(xy, edges, .075, .055)
        new_cost = rank(*revised)
        if new_cost < cost:
            candidates.append((new_cost, *revised))
        else:
            candidates.append((cost, xy, edges))

    best = np.inf
    for _, xy, edges in sorted(candidates, key=lambda row: row[0])[:finalists]:
        cost, xy, edges = improve(xy, edges)
        if cost < best:
            best, best_xy, best_edges = cost, xy, edges
    best_xy, best_edges = polish(best_xy, best_edges, n, direct, pairs, stretch, cut)
    # Branch sweep
    # Only relinquish reach where service costs much more per resident
    # than the network average. Peel a branch with no peak or replace
    # a bend by a chord. Neither operation can lengthen any trip.
    def extent(points, links):
        size = np.linalg.norm(points[links[:, 0]] - points[links[:, 1]], axis=1).sum()
        served = assign_points(x, points, links)[2] <= RADIUS**2
        return size, w[served].sum()

    length, reach = extent(best_xy, best_edges)
    core = core_mask(len(best_xy), best_edges, n)
    graph = nx.Graph()
    graph.add_edges_from(best_edges[core].tolist())
    exposed = sum(math.dist(best_xy[i], best_xy[j]) for i, j in nx.bridges(graph))
    for budget in (.010, .005):
        short = shortcut(best_xy, best_edges, n, free_x, free_w, requested - budget)
        if len(short) == len(best_edges):
            break
        points, short = simplify(best_xy, short, n)
        size, covered = extent(points, short)
        if covered < goal - budget or (length - size)*reach < 1.2*(reach - covered)*length:
            continue
        # Shorter track changes the denominator of the bridge fraction.
        # Bound the increase even if every vulnerable span stays intact.
        if size < .998*length and exposed * (1./size - 1./length) <= .003:
            best_xy, best_edges = points, short
            break
    return {"nodes": best_xy.tolist(), "links": best_edges.tolist(), "peaks": list(range(n))}


def flow_prices(xy, edges, n, pair_weights):
    """Marginal detour along fixed shortest routes, an upper bound after a shape edit."""
    m = len(xy)
    a, b = edges.T
    lengths = np.linalg.norm(xy[a] - xy[b], axis=1)
    graph = coo_matrix((lengths, (a, b)), shape=(m, m)).tocsr()
    routes, predecessors = dijkstra(graph, directed=False, indices=np.arange(n), return_predecessors=True)
    index = {(min(i, j), max(i, j)):
        k for k, (i, j) in enumerate(edges.tolist())}
    flow = np.zeros(len(edges))
    for src in range(n):
        load = np.zeros(m)
        load[:src] = pair_weights[src, :src]
        for v in np.argsort(-routes[src], kind='stable'):
            if load[v] <= 0.0 or v == src:
                continue
            u = predecessors[src, v]
            load[u] += load[v]
            flow[index[min(v, u), max(v, u)]] += load[v]
    mode = core_mask(m, edges, n)
    g = nx.Graph()
    g.add_edges_from(edges[mode].tolist())
    bridge = np.zeros(len(edges))
    for i, j in nx.bridges(g):
        bridge[index[min(i, j), max(i, j)]] = 1.0
    return np.column_stack((flow, bridge, mode.astype(float)))


def geometry_grid(x):
    """Small square lists for span queries and local disk contacts."""
    width = 64
    cells = np.clip((x + 32.0).astype(np.int32), 0, width - 1)
    key = cells[:, 0]*width + cells[:, 1]
    order = np.argsort(key, kind='stable').astype(np.int32)
    start = np.r_[0, np.cumsum(np.bincount(key, minlength=width*width))].astype(np.int32)
    tree = cKDTree(x)
    centers = (np.indices((width, width)).reshape(2, -1).T - 31.5)
    close = tree.query_ball_point(centers, 2.25, return_sorted=True)
    def pack(ls):
        return np.array([i for row in ls for i in row], np.int32), np.r_[0, np.cumsum([len(r) for r in ls])].astype(np.int32)
    return order, start, *pack(close), *pack(tree.query_ball_point(x, 2*RADIUS - 0.00004, return_sorted=True))


@njit
def edit_reach(x, w, grid, count, ax, ay, bx, by, sign):
    """Count unique residents while a track segment is temporarily replaced."""
    order, start = grid[0], grid[1]
    lo = int(min(ax, bx) + 32.0 - RADIUS)
    hi = int(max(ax, bx) + 32.0 + RADIUS)
    bottom = int(min(ay, by) + 32.0 - RADIUS)
    top = int(max(ay, by) + 32.0 + RADIUS)
    change = 0.0
    for ix in range(lo, hi + 1):
        base = ix*64
        for k in range(start[base + bottom], start[base + top + 1]):
            i = order[k]
            if project(x[i, 0], x[i, 1], ax, ay, bx, by)[0] <= RADIUS**2:
                if count[i] == 0:
                    change += w[i]
                count[i] += sign
                if count[i] == 0:
                    change -= w[i]
    return change


@njit
def propose_point(x, grid, ax, ay, bx, by, cx, cy, kind, heat):
    """Try intersections of two service disks, projections or continuous steps."""
    q = np.random.random()
    if q < 0.17:
        r = (0.05 + 0.6*heat)*np.random.random()**1.8
        return cx + r*np.random.randn(), cy + r*np.random.randn()
    key = int(cx + 32.0)*64 + int(cy + 32.0)
    ix, starts, nb, off = grid[2], grid[3], grid[4], grid[5]
    if starts[key] == starts[key + 1]:
        return cx, cy
    i = ix[np.random.randint(starts[key], starts[key + 1])]
    u, v = x[i, 0], x[i, 1]
    rad = RADIUS - 0.000003
    if q < 0.73:
        j = nb[np.random.randint(off[i], off[i + 1])]
        dx = x[j, 0] - u
        dy = x[j, 1] - v
        d2 = dx*dx + dy*dy
        if 0.0 < d2 < 4.0*rad*rad:
            z = math.sqrt(rad*rad/d2 - 0.25)
            if dx*(cy - v) < dy*(cx - u):
                z = -z
            return u + 0.5*dx - z*dy, v + 0.5*dy + z*dx
    if kind == 1:
        tx, ty = ax, ay
    elif q < 0.87:
        _, tx, ty, _ = project(u, v, ax, ay, bx, by)
    else:
        tx, ty = cx, cy
    dx, dy = tx - u, ty - v
    length = math.hypot(dx, dy)
    if length <= 1.e-9:
        return cx, cy
    return u + rad*dx/length, v + rad*dy/length


@njit
def link_in(a, b, e, links, adj, deg):
    links[e, 0], links[e, 1] = a, b
    adj[a, deg[a]] = e
    adj[b, deg[b]] = e
    deg[a] += 1
    deg[b] += 1


@njit
def link_out(i, e, adj, deg):
    for k in range(deg[i]):
        if adj[i, k] == e:
            deg[i] -= 1
            adj[i, k] = adj[i, deg[i]]
            return


def route_quality(points, links, n, inv, pairs):
    a, b = links.T
    weight = np.linalg.norm(points[a] - points[b], axis=1)
    graph = coo_matrix((weight, (a, b)), shape=(len(points), )*2).tocsr()
    route = dijkstra(graph, directed=False, indices=np.arange(n))[:, :n]
    ratios = route*inv
    bridge = nx.Graph()
    bridge.add_edges_from(links[core_mask(len(points), links, n)].tolist())
    risk = sum(math.dist(points[i], points[j]) for i, j in nx.bridges(bridge))
    return weight.sum(), ratios, risk/weight.sum()


def anchor_fit(points, links, x, w, n, costs, release=0.0, tol=0.00012):
    choice, param, dist = assign_points(x, points, links)
    ids = np.flatnonzero(dist <= RADIUS**2 + 1.e-11)
    if not len(ids):
        return points, links
    ids = ids[np.lexsort((param[ids], choice[ids]))]
    sel = choice[ids].astype(np.int32)
    a, b = links[sel].T
    c = points[a] + (points[b] - points[a])*param[ids, None]
    start = len(points)
    dense = np.vstack((points, c))
    offsets = np.r_[0, np.cumsum(1 + np.bincount(sel, minlength=len(links)))].astype(np.int32)
    idx = np.arange(len(ids)) + sel
    extra = np.arange(start, start + len(ids))
    chain = np.empty((len(links) + len(ids), 2), np.int32)
    chain[offsets[:-1], 0] = links[:, 0]
    chain[offsets[1:] - 1, 1] = links[:, 1]
    chain[idx, 1] = extra
    chain[idx + 1, 0] = extra
    weight = np.repeat(costs, np.diff(offsets))
    anchors = x[ids].copy()
    grad = tighten(dense, chain, anchors, n, start, weight)
    if release > 0.0:
        strength = np.linalg.norm(grad, axis=1)
        priority = np.argsort(-strength**1.5/(w[ids] + 1.e-11), kind='stable')
        drop = priority[(np.cumsum(w[ids][priority]) < release) & (strength[priority] > 0.06)]
        anchors[drop, 0] = 200.0
        tighten(dense, chain, anchors, n, start, weight)
    return compact(dense, chain, n, tol=tol)


def add_forks(xy, edges, n):
    """Give each peak the option to share two outgoing links."""
    e = edges.copy()
    starts = []
    attach = [[] for i in range(len(xy))]
    for k, (a, b) in enumerate(edges.tolist()):
        attach[a].append((k, b, 0))
        attach[b].append((k, a, 1))
    for i, inc in enumerate(attach):
        if len(inc) < 2 or (i >= n and len(inc) < 4):
            continue
        best = (-0.494, None, None)
        for j, (a, x, h) in enumerate(inc):
            for b, y, t in inc[:j]:
                u, v = xy[i] - xy[x], xy[i] - xy[y]
                cosine = u @ v/max(1.e-10, math.hypot(*u)*math.hypot(*v))
                if cosine > best[0]:
                    best = cosine, (a, h), (b, t)
        if best[1] is not None:
            for k, r in best[1:]:
                e[k, r] = len(xy) + len(starts)
            starts.append(i)
    if not starts:
        return xy, e
    add = np.column_stack((np.array(starts), np.arange(len(xy), len(xy) + len(starts))))
    return np.vstack((xy, xy[starts])), np.vstack((e, add)).astype(np.int32)


@njit
def rail_tree(n, m, links, dist, adj, degree, skip):
    """Return each vertex's bridge chain, exposed depth and ungated access."""
    par = np.full(m, -1, np.int32)
    enter = np.full(m, -1, np.int32)
    low = np.empty(m, np.int32)
    pred = np.empty(m, np.int32)
    pos = np.zeros(m, np.int32)
    stack = np.empty(m, np.int32)
    seen = np.empty(m, np.int32)
    count = np.zeros(m, np.int32)
    root = np.full(m, -1, np.int32)
    label = np.empty(m, np.int32)
    rise = np.zeros(m)
    spurs = np.zeros(m)
    loc = np.zeros(m, np.int32)
    size = components = 0
    for r in range(n):
        if enter[r] >= 0:
            continue
        components += 1
        h = 0
        stack[0] = r
        enter[r] = low[r] = size
        root[r] = r
        seen[size] = r
        count[r] = 1
        size += 1
        while h >= 0:
            u = stack[h]
            if pos[u] < degree[u]:
                e = adj[u, pos[u]]
                pos[u] += 1
                if skip[e]:
                    continue
                v = links[e, 0] + links[e, 1] - u
                if enter[v] < 0:
                    h += 1
                    stack[h] = v
                    enter[v] = low[v] = size
                    root[v] = r
                    seen[size] = v
                    size += 1
                    par[v] = u
                    pred[v] = e
                    if v < n:
                        count[v] = 1
                elif par[u] != v:
                    low[u] = min(low[u], enter[v])
            else:
                h -= 1
                v = par[u]
                if v >= 0:
                    low[v] = min(low[v], low[u])
                    count[v] += count[u]
    amount = 0.0
    for i in range(size):
        a = seen[i]
        b = par[a]
        if b < 0:
            label[a] = a
            continue
        rise[a] = rise[b]
        spurs[a] = spurs[b]
        label[a] = label[b]
        if low[a] > enter[b]:
            if count[a] > 0:
                amount += dist[pred[a]]
                rise[a] += dist[pred[a]]
                loc[a] = label[b]
                label[a] = a
            else:
                spurs[a] += dist[pred[a]]
    return components, amount, root, label, enter, loc, rise, spurs


@njit
def bridge_change(a, b, length, count, amount, root, label, enter, loc, rise, spurs):
    if root[a] < 0 or root[b] < 0:
        return 1.e6
    if count > 1:
        if root[a] == root[b]:
            return 1.e6
        return amount + spurs[a] + spurs[b] + length
    i = label[a]
    j = label[b]
    while i != j:
        if enter[i] > enter[j]:
            i = loc[i]
        else:
            j = loc[j]
    return amount - rise[a] - rise[b] + 2.0*rise[i]


@njit
def link_masks(P, links, x, w, grid):
    """List the cells touched by each old and potential new link."""
    order, start = grid[0], grid[1]
    offsets = np.zeros(len(links) + 1, np.int32)
    data = np.empty(max(100, len(links)*12), np.int32)
    h = 0
    for e in range(len(links)):
        a, b = links[e, 0], links[e, 1]
        ax, ay = P[a, 0], P[a, 1]
        bx, by = P[b, 0], P[b, 1]
        lo = int(min(ax, bx) + 32.0 - RADIUS)
        hi = int(max(ax, bx) + 32.0 + RADIUS)
        lower = int(min(ay, by) + 32.0 - RADIUS)
        upper = int(max(ay, by) + 32.0 + RADIUS)
        for k in range(lo, hi + 1):
            for j in range(start[64*k + lower], start[64*k + upper + 1]):
                i = order[j]
                if project(x[i, 0], x[i, 1], ax, ay, bx, by)[0] <= RADIUS**2:
                    if h == len(data):
                        z = np.empty(2*h, np.int32)
                        z[:h] = data
                        data = z
                    data[h] = i
                    h += 1
        offsets[e + 1] = h
    return offsets, data


@njit
def travel_delta(u, v, arc, dist, original, weights, bias):
    """A simple shortest route uses the new link at most once."""
    n = len(original)
    plain = rank = loss = 0.0
    for i in range(n):
        left = dist[u, i] + arc
        right = dist[v, i] + arc
        for j in range(i):
            d = min(dist[i, j], left + dist[v, j], right + dist[u, j])
            gap = d - original[i, j]
            z = gap*weights[i, j]
            plain += z
            rank += gap*bias[i, j]
            if z > 0.0:
                loss += z
    return plain, rank, loss


@njit
def screen_links(indices, m, links, ds, tree, dist, original, unif, bias, counts, w, mask,
                 exp, rate, dmax, rmax, pmax, recover, budget, price):
    ng, risk, root, label, enter, loc, rise, spurs = tree
    offsets, hits = mask
    length = lost = 0.0
    for h in indices:
        length += ds[h]
        for j in range(offsets[h], offsets[h + 1]):
            c = hits[j]
            counts[c] -= 1
            if counts[c] == 0:
                lost += w[c]
    # Candidate -1 deletes a redundant chain without replacing it.
    chosen = -2
    best = -0.05
    ret = np.zeros(7)
    for h in range(m - 1, len(links)):
        u, v = 0, 0
        link = 0.0
        exposure = risk
        if h == m - 1:
            if ng != 1:
                continue
        else:
            link = ds[h]
            if link > length + 1.3:
                break
            u, v = links[h, 0], links[h, 1]
            exposure = bridge_change(u, v, link, ng, risk, root, label, enter, loc, rise, spurs)
        newlen = exp - length + link
        share = exposure/newlen
        if share > rmax + 0.000001:
            continue
        change = -lost
        if h >= m:
            for j in range(offsets[h], offsets[h + 1]):
                c = hits[j]
                if counts[c] == 0:
                    change += w[c]
        debt = max(0.0, -change - budget)
        if debt > recover:
            continue
        credit = min(0.012, max(0.0, change))
        benefit = length - link + price*(0.68*credit - 1.08*debt) - 0.09*price*max(0.0, -change - debt)
        if benefit < best - 1.2:
            continue
        direct, rank, loss = travel_delta(u, v, link, dist, original, unif, bias)
        delta = max(direct, rank)
        if delta > dmax or loss > pmax:
            continue
        surplus = max(0.0, (share - rate)*exp)
        value = benefit - 0.13*surplus - 40.0*delta - 0.50*max(0.0, delta - 0.003)*exp
        if value > best:
            chosen = h if h >= m else -1
            best = value
            ret[0], ret[1], ret[2] = length - link, change, share
            ret[3], ret[4], ret[5], ret[6] = direct, rank, loss, value
    for h in indices:
        for j in range(offsets[h], offsets[h + 1]):
            counts[hits[j]] += 1
    return chosen, ret


def span_groups(xy, arcs, n):
    """Partition the rail used by trips into sections with no intermediate stop or branch."""
    rows = [[] for a in xy]
    keep = core_mask(len(xy), arcs, n)
    for e, (a, b) in enumerate(arcs.tolist()):
        rows[a].append((e, b))
        rows[b].append((e, a))
    picked = np.zeros(len(arcs), bool)
    chains = []
    for u, neighbors in enumerate(rows):
        if u >= n and len(neighbors) == 2:
            continue
        for h, v in neighbors:
            if picked[h] or not keep[h]:
                continue
            chain = [h]
            picked[h] = True
            while v >= n and len(rows[v]) == 2:
                h, v = rows[v][int(rows[v][0][0] == h)]
                if picked[h]:
                    break
                chain.append(h)
                picked[h] = True
            chains.append(np.array(chain, np.int32))
    return chains


def alter_sections(xy, edges, n, x, w, grid, orig, uniform, bias, limit, cap, dev, reserve, price, recover, detail):
    num = len(xy)
    m = len(edges)
    length = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    current = length.sum()
    # Cheap, short replacement links between all existing bends and junctions.
    options = cKDTree(xy).query_pairs(12.0, output_type='ndarray')
    exists = np.zeros((num, num), bool)
    exists[edges[:, 0], edges[:, 1]] = True
    exists[edges[:, 1], edges[:, 0]] = True
    a, b = options.T
    distance = np.linalg.norm(xy[a] - xy[b], axis=1)
    selected = np.flatnonzero((distance > 0.003) & ~exists[a, b])
    selected = selected[np.lexsort((a[selected], b[selected], distance[selected]))]
    links = np.vstack((edges, options[selected])).astype(np.int32)
    ds = np.r_[length, distance[selected]]
    mask = link_masks(xy, links, x, w, grid)
    count = np.bincount(mask[1][:mask[0][m]], minlength=len(x)).astype(np.int32)
    degree = np.bincount(edges.ravel(), minlength=num).astype(np.int32)
    adj = np.full((num, degree.max()), -1, np.int32)
    degree[:] = 0
    for e, (a, b) in enumerate(edges.tolist()):
        adj[a, degree[a]] = e
        degree[a] += 1
        adj[b, degree[b]] = e
        degree[b] += 1
    skip = np.zeros(m, bool)
    rate = rail_tree(n, num, edges, length, adj, degree, skip)[1]/current
    proposals = []
    for group in span_groups(xy, edges, n):
        if length[group].sum() < 0.2:
            continue
        skip[group] = True
        tree = rail_tree(n, num, edges, length, adj, degree, skip)
        g = coo_matrix((length[~skip], edges[~skip].T), shape=(num, num)).tocsr()
        paths = np.ascontiguousarray(dijkstra(g, directed=False, indices=np.arange(n)).T)
        skip[group] = False
        tests = [group]
        if detail and len(group) > 1:
            # Retain a stub as a local feeder. No new edge may start
            # on one of these stubs, so its length is the only cost.
            count1 = min(4, len(group))
            for h in range(1, count1):
                tests.extend([group[h:], group[:-h]])
            if len(group) > 2:
                tests.append(group[1:-1])
        best = -1.e8
        choice = None
        for idx in tests:
            j, row = screen_links(idx, m, links, ds, tree, paths, orig, uniform, bias, count, w, mask, current,
                               rate, limit, cap, dev, recover, reserve, price)
            if j >= -1 and row[-1] > best:
                keep = np.ones(m, bool)
                keep[idx] = False
                e = edges[keep]
                if j >= 0:
                    e = np.vstack((e, links[j]))
                best = row[-1]
                choice = (row, e)
        if choice:
            proposals.append(choice)
    proposals.sort(key=lambda pair:-pair[0][-1])
    return proposals


def quantities(city, net):
    p = np.asarray(city['peaks'], float)
    xy = np.asarray(net['nodes'], float)
    e = np.asarray(net['links'], np.int32)
    n = len(p)
    data = np.asarray(city['people'], float)
    w = data[:, 2]/data[:, 2].sum()
    x = data[:, :2].copy()
    dist = cdist(p, p)
    inv = 1.0/(dist + np.eye(n))
    rank = np.linspace(1.0, 0.41, n)
    prob = np.outer(rank, rank)
    prob /= np.tril(prob, -1).sum()
    std = (2.0/(n*(n - 1)))*inv
    bias = prob*inv
    pairs = (std + bias)*0.5
    fixed = cKDTree(p).query(x)[0] <= RADIUS
    xx, ww = x[~fixed], w[~fixed]
    return xy, e, n, x, w, xx, ww, dist, inv, std, bias, pairs


@njit
def next_to(links, adj, a, k):
    e = adj[a, k]
    return links[e, 0] + links[e, 1] - a


@njit
def set_part(staged, k, a, b, tag):
    staged[k, 0] = a
    staged[k, 1] = b
    staged[k, 2] = tag


@njit
def draw_point(P, a, b, x, grid, heat):
    ax, ay = P[a, 0], P[a, 1]
    bx, by = P[b, 0], P[b, 1]
    f = np.random.random()
    u, v = ax + f*(bx - ax), ay + f*(by - ay)
    return propose_point(x, grid, ax, ay, bx, by, u, v, 2, heat)


@njit
def stretch_move(P, links, tags, adj, deg, n, nv, m, ids, x, grid, heat, removed, added, gone):
    op = np.random.random()
    i, j = ids[nv], ids[nv + 1]
    if op < 0.34:
        if nv == n:
            return -1, 0, 0, 0
        h = ids[np.random.randint(n, nv)]
        d = deg[h]
        if d == 0:
            return -1, 0, 0, 0
        gone[0] = h
        for k in range(d):
            removed[k] = adj[h, k]
            set_part(added, k, i, next_to(links, adj, h, k), removed[k])
        a = added[0, 1]
        b = added[d - 1, 1]
        cx, cy = P[h, 0], P[h, 1]
        if d > 2 and np.random.random() < 0.47:
            sx = sy = sw = 0.0
            for k in range(d):
                z = added[k, 1]
                f = 1.0/max(0.025, math.hypot(cx - P[z, 0], cy - P[z, 1]))
                sx += P[z, 0]*f
                sy += P[z, 1]*f
                sw += f
            px, py = sx/sw, sy/sw
        else:
            px, py = propose_point(x, grid, P[a, 0], P[a, 1], P[b, 0], P[b, 1], cx, cy, d, heat)
        if px == cx and py == cy:
            return -1, 0, 0, 0
        P[i, 0], P[i, 1] = px, py
        return d, d, 1, 1

    e = np.random.randint(m)
    a, b = links[e, 0], links[e, 1]
    if np.random.random() < 0.5:
        a, b = b, a
    ax, ay, bx, by = P[a, 0], P[a, 1], P[b, 0], P[b, 1]
    removed[0] = e

    if op < 0.59:
        # Regenerate several consecutive bends of one route, or trim an arm.
        if b < n or deg[b] > 2:
            if a < n or deg[a] > 2:
                return -1, 0, 0, 0
            a, b = b, a
        count = 0
        limit = min(6, 1 + int(np.random.random()**2*5.5))
        while b >= n and deg[b] <= 2 and count < limit:
            gone[count] = b
            count += 1
            if deg[b] == 1:
                return count, 0, count, 0
            f = adj[b, int(adj[b, 0] == removed[count - 1])]
            b = links[f, 0] + links[f, 1] - b
            removed[count] = f
        if a == b or count == 0:
            return -1, 0, 0, 0
        mode = np.random.random()
        if mode < 0.62:
            set_part(added, 0, a, b, e)
            return count + 1, 1, count, 0
        if mode < 0.9:
            P[i, 0], P[i, 1] = draw_point(P, a, b, x, grid, heat)
            set_part(added, 0, a, i, e)
            set_part(added, 1, i, b, e)
            return count + 1, 2, count, 1
        # Turn a costly deviation into a spur hanging from its chord.
        p = gone[np.random.randint(count)]
        _, px, py, t = project(P[p, 0], P[p, 1], P[a, 0], P[a, 1], P[b, 0], P[b, 1])
        if t < 0.01 or t > 0.99:
            return -1, 0, 0, 0
        P[i, 0], P[i, 1] = px, py
        P[j, 0], P[j, 1] = P[p, 0], P[p, 1]
        set_part(added, 0, a, i, e)
        set_part(added, 1, i, b, e)
        set_part(added, 2, i, j, -1)
        return count + 1, 3, count, 2

    if op < 0.835:
        px, py = draw_point(P, a, b, x, grid, heat)
        P[i, 0], P[i, 1] = px, py
        if op < 0.72:
            set_part(added, 0, a, i, e)
            set_part(added, 1, i, b, e)
            return 1, 2, 0, 1
        _, tx, ty, t = project(px, py, ax, ay, bx, by)
        if t < 0.015 or t > 0.985:
            set_part(added, 0, i, a if t < 0.5 else b, -1)
            return 0, 1, 0, 1
        P[j, 0], P[j, 1] = tx, ty
        set_part(added, 0, a, j, e)
        set_part(added, 1, j, b, e)
        set_part(added, 2, i, j, -1)
        return 1, 3, 0, 2

    # Reconnect an off-route tree. A leaf may become part of a trunk.
    if tags[e, 2] != 0.0 or deg[a] < 2:
        return -1, 0, 0, 0
    f = adj[a, np.random.randint(deg[a])]
    if f == e:
        return -1, 0, 0, 0
    c = links[f, 0] + links[f, 1] - a
    if op < 0.90 or b < n or deg[b] != 1:
        set_part(added, 0, b, c, e)
        return 1, 1, 0, 0
    u, v = a, c
    if op > 0.945:
        ds = 1.35
        found = -1
        for k in range(m):
            if k == e:
                continue
            s, t = links[k, 0], links[k, 1]
            val, _, _, _ = project(bx, by, P[s, 0], P[s, 1], P[t, 0], P[t, 1])
            if val < ds:
                found, ds = k, val
        if found < 0:
            return -1, 0, 0, 0
        f = found
        u, v = links[f, 0], links[f, 1]
    removed[1] = f
    # Only two new edges are needed when a leaf is inserted into a line.
    set_part(added, 0, u, b, f)
    set_part(added, 1, v, b, f)
    return 2, 2, 0, 0


@njit
def deform_energy(length, pop, travel, risk, goal, rate, cap, toll, k):
    gap = goal - pop
    penalty = rate*(0.83*gap + 0.60*max(-gap - 0.00055, 0.0) + 0.40*max(gap, 0.0) + 0.85*max(gap - 0.006, 0.0))
    return (length + penalty + toll*(0.12*travel + 0.32*max(0.0, travel) + 2.1*max(0.0, travel - 0.003))
            + 1.65*max(0.0, risk - cap*length) + 0.00065*k)


@njit
def deform(xy, edges, loads, n, x, w, grid, goal, price, cap, steps, seed, temp, toll):
    """Keep every peak fixed. Track exact coverage and a path-length upper bound."""
    np.random.seed(seed)
    nv = len(xy)
    m = len(edges)
    size = nv + min(2000, nv + 240)
    P = np.zeros((size, 2))
    P[:nv] = xy
    maxe = m + size - nv + 5
    links = np.zeros((maxe, 2), np.int32)
    tags = np.zeros((maxe, 3))
    tags[:m] = loads
    deg = np.zeros(size, np.int32)
    for k in range(m):
        deg[edges[k, 0]] += 1
        deg[edges[k, 1]] += 1
    maxd = max(14, deg.max() + 5)
    adj = np.empty((size, maxd), np.int32)
    deg[:] = 0
    ids = np.arange(size, dtype=np.int32)
    pos = np.arange(size, dtype=np.int32)
    hits = np.zeros(len(x), np.int32)
    pop = track = risk = travel = 0.0
    for k in range(m):
        a, b = edges[k, 0], edges[k, 1]
        link_in(a, b, k, links, adj, deg)
        d = math.hypot(P[a, 0] - P[b, 0], P[a, 1] - P[b, 1])
        track += d
        risk += d*tags[k, 1]
        pop += edit_reach(x, w, grid, hits, P[a, 0], P[a, 1], P[b, 0], P[b, 1], 1)
    old = np.empty(maxd, np.int32)
    new = np.empty((maxd, 3), np.int32)
    gone = np.empty(maxd, np.int32)
    copy = np.empty((maxd, 3))
    out = xy.copy()
    lines = edges.copy()
    best = cost = deform_energy(track, pop, travel, risk, goal, price, cap, toll, nv)
    accepted = 0
    for it in range(steps):
        heat = math.exp(-4.65*it/steps)
        tau = temp*heat
        if nv + 2 >= size:
            break
        nc, na, ng, ni = stretch_move(P, links, tags, adj, deg, n, nv, m, ids, x, grid, heat, old, new, gone)
        if nc < 0 or nv + ni - ng < n or m + na - nc >= maxe:
            continue
        ok = True
        for t in range(ni):
            h = ids[nv + t]
            if abs(P[h, 0]) > 30.0 or abs(P[h, 1]) > 30.0:
                ok = False
        if not ok:
            continue
        gain = length = dt = dr = 0.0
        for h in range(nc):
            e = old[h]
            a, b = links[e, 0], links[e, 1]
            d = math.hypot(P[a, 0] - P[b, 0], P[a, 1] - P[b, 1])
            length -= d
            dt -= tags[e, 0]*d
            dr -= tags[e, 1]*d
        for h in range(na):
            a, b, f = new[h, 0], new[h, 1], new[h, 2]
            if a == b or deg[a] + na > maxd or deg[b] + na > maxd:
                ok = False
                break
            if pos[a] < nv and pos[b] < nv:
                for j in range(deg[a]):
                    if next_to(links, adj, a, j) == b:
                        ok = False
                        break
            if not ok:
                break
            d = math.hypot(P[a, 0] - P[b, 0], P[a, 1] - P[b, 1])
            if d < 0.0007:
                ok = False
                break
            length += d
            if f >= 0:
                dt += d*tags[f, 0]
                dr += d*tags[f, 1]
        if not ok or length > 1.95 + 5.0*tau:
            continue
        for h in range(nc):
            e = old[h]
            a, b = links[e, 0], links[e, 1]
            gain += edit_reach(x, w, grid, hits, P[a, 0], P[a, 1], P[b, 0], P[b, 1], -1)
        for h in range(na):
            a, b = new[h, 0], new[h, 1]
            gain += edit_reach(x, w, grid, hits, P[a, 0], P[a, 1], P[b, 0], P[b, 1], 1)
        score = deform_energy(track + length, pop + gain, travel + dt, risk + dr, goal, price, cap, toll, nv + ni - ng)
        if score > cost and np.random.random() >= math.exp((cost - score)/tau):
            for h in range(na):
                a, b = new[h, 0], new[h, 1]
                edit_reach(x, w, grid, hits, P[a, 0], P[a, 1], P[b, 0], P[b, 1], -1)
            for h in range(nc):
                e = old[h]
                a, b = links[e, 0], links[e, 1]
                edit_reach(x, w, grid, hits, P[a, 0], P[a, 1], P[b, 0], P[b, 1], 1)
            continue
        # Copy the route loads before exchanging or recycling any links.
        for h in range(na):
            f = new[h, 2]
            for y in range(3):
                copy[h, y] = tags[f, y] if f >= 0 else 0.0
        for h in range(nc):
            for j in range(h + 1, nc):
                if old[h] < old[j]:
                    old[h], old[j] = old[j], old[h]
        for h in range(nc):
            e = old[h]
            a, b = links[e, 0], links[e, 1]
            link_out(a, e, adj, deg)
            link_out(b, e, adj, deg)
            m -= 1
            if e != m:
                a, b = links[m, 0], links[m, 1]
                link_out(a, m, adj, deg)
                link_out(b, m, adj, deg)
                link_in(a, b, e, links, adj, deg)
                for y in range(3):
                    tags[e, y] = tags[m, y]
        nv += ni
        for h in range(ng):
            i = gone[h]
            k = pos[i]
            nv -= 1
            j = ids[nv]
            ids[nv] = i
            pos[i] = nv
            ids[k] = j
            pos[j] = k
        for h in range(na):
            a, b = new[h, 0], new[h, 1]
            link_in(a, b, m, links, adj, deg)
            for y in range(3):
                tags[m, y] = copy[h, y]
            m += 1
        track += length
        pop += gain
        travel += dt
        risk += dr
        cost = score
        accepted += 1
        if cost < best - 0.002 and pop >= goal - 0.012:
            best = cost
            out = P[ids[:nv]].copy()
            lines = links[:m].copy()
            for h in range(m):
                lines[h, 0] = pos[links[h, 0]]
                lines[h, 1] = pos[links[h, 1]]
    return out, lines, accepted


def variants(p, x, w, total, cell, tree, cycles=2):
    groups = tree.query_ball_point(x, 2.0, return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(r) for r in groups])]
    ring = np.array([j for r in groups for j in r], np.int32)
    previous = np.log1p(w*total)
    close = tree.query(x, k=5)[1][:, 1:]
    smooth = previous[close].mean(axis=1) - previous
    local = np.add.reduceat(w[ring], offsets[:-1])*total
    radius = np.linalg.norm(x, axis=1)
    rank = (local/(local + 33000.0))*0.7 + (0.30/(1.0 + (radius/12.0)**2))
    rng = np.random.default_rng(83051)
    seen = []
    def attempt(z):
        top = np.flatnonzero(z >= np.maximum.reduceat(z[ring], offsets[:-1]))
        if len(top) < 5:
            return
        q = x[top[np.argsort(-z[top], kind="stable")[:len(p)]]]
        t = targets(q, x, z, total, cell)[0]
        seen.append((t, float(rank @ (w - z))))
    for s in range(cycles):
        shake = rng.standard_normal(len(w))
        theta = np.pi*s/max(1, cycles)
        d = np.tanh(x @ np.array([np.cos(theta), np.sin(theta)])/13.0)
        for sign in [-1, 1]:
            for e in (0.16*shake + 0.02*smooth, 0.34*d + 0.055*shake):
                z = w*np.exp(sign*e)
                attempt(z/z.sum())
    for t in (0.06, 0.17):
        z = w*np.exp(t*smooth)
        attempt(z/z.sum())
    return np.asarray(seen)


def reserve(p, x, w, total, tree, cell):
    """Smooth changes using city-wide population structure and peak concentration."""
    near = tree.query(x, k=5)[1][:, 1:]
    levels = np.log1p(w*total)
    rough = np.mean(np.abs(levels[:, None] - levels[near]), axis=1) @ w
    radial = np.linalg.norm(x, axis=1)
    local = cdist(p, x)
    close = w[local.min(axis=0) <= 2.0].sum()
    small = unit((6.0 - total*1.e-6)/2.5)
    room = unit((rough - 0.55)/0.23)
    inner = w[radial <= 8].sum()
    central = unit((inner - 0.14)/0.18)
    sparse = unit((0.62 - close)/0.24)
    return 0.006 + 0.007*small + 0.026*room*(0.32 + 0.68*small) + 0.009*sparse*(1.0 - central)*small


def stop_sets(p, x, w):
    """Unobserved station selection can concentrate in one region of the city."""
    n = len(p)
    rank = np.linspace(1.0, 0.4, n)
    mass = (cdist(p, x) <= 2.0) @ w
    radius = np.linalg.norm(p, axis=1)
    center = 1.0/(1.0 + (radius/13.0)**1.5)
    dense = np.sqrt(0.001 + mass)
    priors = [np.ones(n), rank, center, dense, rank*center*dense]
    rng = np.random.default_rng(729523)
    mask = np.zeros((68, n))
    for k in range(len(mask)):
        if k < len(priors) - 1:
            priority = priors[k + 1]
            size = min(n, max(20, n//2))
        else:
            chosen = priors[k%len(priors)]
            priority = chosen/np.maximum(0.00001, rng.exponential(size=n))
            size = rng.integers(min(20, n), n + 1)
        mask[k, np.argsort(-priority, kind='stable')[:size]] = 1.0
    den = mask.sum(axis=1)
    return (mask[:, :, None]*mask[:, None, :]/(den*(den - 1))[:, None, None]).reshape(len(mask), n*n)


def break_shares(xy, edges, n, size):
    """Group exposed length by the partition of the peaks made by each cut."""
    g = nx.Graph()
    g.add_edges_from(edges[core_mask(len(xy), edges, n)].tolist())
    bridges = list(nx.bridges(g))
    g.remove_edges_from(bridges)
    groups = list(nx.connected_components(g))
    part = {v:
        i for i, ls in enumerate(groups) for v in ls}
    tree = nx.Graph()
    tree.add_nodes_from(range(len(groups)))
    marks = [0]*len(groups)
    for i in range(n):
        marks[part[i]] |= 1<<i
    for u, v in bridges:
        tree.add_edge(part[u], part[v], length=math.dist(xy[u], xy[v]))
    # The root contains the same peak in every candidate. The remaining
    # bits therefore identify the same cut regardless of node numbering.
    loads = {}
    for a, b in reversed(list(nx.dfs_edges(tree, part[0]))):
        mask = marks[b]
        if mask:
            loads[mask] = loads.get(mask, 0.0) + tree[a][b]['length']/size
            marks[a] |= mask
    return loads


def coverage_quota(p, x, w, total, tree, cell, start):
    """Use nearby population profiles to check the initial coverage estimate."""
    table = variants(p, x, w, total, cell, tree)
    if not len(table):
        return start
    cap = np.clip(reserve(p, x, w, total, tree, cell)*0.55, 0.004, 0.015)
    profile = table[:, 0] + table[:, 1]
    low, high, tail = np.quantile(profile, [0.05, 0.85, 0.95])
    core = w[np.linalg.norm(x, axis=1) <= 8.0].sum()
    near = w[cdist(p, x).min(axis=0) <= 2.0].sum()
    # An unusually small central catchment can leave most of the population
    # in another part of the window. Test the high estimate when it varies.
    edge = unit((0.18 - core)/0.09)*unit((0.61 - near)/0.08)*unit((tail - low - 0.028)/0.03)
    guard = high - 0.012 + min(tail - high + 0.002, 0.024*edge)
    horizon = np.clip(guard, start - cap, max(start, min(0.97, start + 0.008 + 0.018*edge)))

    # Measure how quickly the local service population changes across a catchment.
    # A dense continuous agglomeration still gets the full coverage allowance.
    hood = tree.query_ball_point(x, 2.0, return_sorted=True)
    head = np.r_[0, np.cumsum([len(r) for r in hood])]
    ring = np.array([j for a in hood for j in a], np.int32)
    neighbors = tree.query(x, k=5)[1][:, 1:]
    population = np.add.reduceat(w[ring], head[:-1])*total
    level = np.log1p(population)
    variation = np.abs(level[:, None] - level[neighbors]).mean(axis=1) @ w
    urban = w[population >= 60000.0].sum()
    relief = unit((variation - 0.130)/0.031)*unit((0.685 - urban)/0.27)*unit((near - 0.335)/0.112)
    return horizon - 0.042*relief


def improve_mesh(city, net, steps=820000, sweeps=4, rounds=4):
    n = len(city['peaks'])
    if n < 5 or len(net['nodes']) > 1500 or len(city['people']) > 14500:
        return net
    xy, edges, n, x, w, xx, ww, dist, inv, std, bias, pairs = quantities(city, net)
    if not len(xx) or len(edges) > 1800 or ww.sum() < 1.e-6:
        return net
    total = sum(row[2] for row in city['people'])
    tree = cKDTree(x)
    cell = np.median(tree.query(x, k=2)[0][:, 1])*0.927
    base, initial, risk = route_quality(xy, edges, n, inv, pairs)
    old = initial*dist
    direct = np.tril(old*std, -1).sum()
    bound = (0.007 + 0.007*unit((direct - 1.36)/0.07))
    increase = (0.004 + 0.003*unit(risk/0.075))*(1.0 - 0.52*unit((risk - 0.20)/0.06))
    # Larger but still bounded path changes in districts with weak outer peaks.
    center = xy[:n]
    mass = (cdist(center, x) <= 2.0) @ w*total
    weak = np.mean(1.0/(1.0 + (mass/18000.0)**3))
    spread = unit((weak - 0.08)/0.36)
    slack = unit((1.435 - direct)/0.055)
    diffuse = unit((6.5 - total*1.e-6)/3.5)
    bound += 0.002 + 0.024*spread + 0.014*slack*diffuse
    # Allow a little more shared track where there are few exposed routes.
    room = unit((0.20 - risk)/0.105)*(0.40 + 0.60*max(diffuse, spread))
    increase += room*(0.006 + 0.006*spread)
    cushion = 0.002 + 0.003*room
    first = break_shares(xy, edges, n, base)
    stops = stop_sets(xy[:n], x, w)
    grid = geometry_grid(xx)
    neighbors = tree.query_ball_point(x, 2.0, return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(seq) for seq in neighbors])]
    ids = np.array([j for seq in neighbors for j in seq], np.int32)
    def reach(pts, arc):
        return ww[assign_points(xx, pts, arc)[2] <= RADIUS**2].sum()
    def length(pts, arc):
        return np.linalg.norm(pts[arc[:, 0]] - pts[arc[:, 1]], axis=1).sum()
    fixed = 1.0 - ww.sum()
    start = reach(xy, edges) + fixed
    target = coverage_quota(xy[:n], x, w, total, tree, cell, start)
    floor = max(0.0, target - fixed)
    shortest = base if start >= target - 1.e-10 else np.inf

    def accept(z, e):
        """Apply the same service limits to every stage of the search."""
        nonlocal shortest, xy, edges
        if len(z) > 1800 or length(z, e) >= shortest - 0.003:
            return 'length'
        covered = reach(z, e)
        if covered < floor - 1.e-10:
            return 'coverage'
        size, rat, weak = route_quality(z, e, n, inv, pairs)
        if weak > risk + increase or not np.isfinite(rat).all():
            return 'exposure'
        delta = rat - initial
        gap = np.tril(delta*dist, -1)
        dt = max((gap*std).sum(), (gap*bias).sum())
        harm = (np.maximum(0.0, gap)*std).sum()
        if dt > bound or harm > bound + 0.029:
            return 'travel'
        stress = stops @ delta.reshape(-1)
        if np.quantile(stress, 0.95) > bound + 0.020 or stress.max() > bound + 0.044:
            return 'travel'
        cuts = break_shares(z, e, n, size)
        # For any hidden subset, only cuts with a counted stop on both
        # sides contribute. Ignore improvements to bound the worst increase.
        extra = sum(max(0.0, v - first.get(key, 0.0)) for key, v in cuts.items())
        if extra > increase + cushion:
            return 'exposure'
        shortest, xy, edges = size, z, e
        return 'accepted'
    def repair(z, e, always=False):
        if always:
            z, e = relax(z, e, xx, ww, n)
        if reach(z, e) < floor - 1.e-10:
            z, e = extend(z, e, x, w, target - 1.e-10, ids, offsets)
        accept(z, e)
        short = shortcut(z, e, n, xx, ww, floor - 1.e-10)
        if len(short) != len(e):
            z, e = simplify(z, short, n, tolerance=0.0001)
            accept(z, e)
        z, e = relax(z, e, xx, ww, n)
        accept(z, e)
    def marginal():
        short = shortcut(xy, edges, n, xx, ww, floor - 0.017)
        gap = reach(xy, edges) - reach(xy, short)
        return np.clip((shortest - length(xy, short))/max(0.001, gap), 110.0, 1950.0)
    repair(xy, edges)
    if not np.isfinite(shortest):
        shortest = base
        target = start
        floor = target - fixed
    for trim in (0.013, 0.006):
        short = shortcut(xy, edges, n, xx, ww, floor - trim)
        repair(*simplify(xy, short, n), always=True)

    def forks():
        """Tune the cost of unprotected spans while fitting shared junctions."""
        nodes, lines = add_forks(xy, edges, n)
        scores = flow_prices(nodes, lines, n, pairs)
        for toll in (80.0, 45.0, 118.0):
            low, high = 0.0, 1.36
            for _ in range(5):
                price = (low + high)/2.0
                z, e = anchor_fit(nodes, lines, xx, ww, n, 1.0 + scores[:, 0]*toll + scores[:, 1]*price)
                result = accept(z, e)
                if result == 'exposure':
                    low = price
                elif result == 'length':
                    cuts = break_shares(z, e, n, length(z, e))
                    add = sum(max(0.0, v - first.get(key, 0.0)) for key, v in cuts.items())
                    if add > increase + cushion or sum(cuts.values()) > risk + increase:
                        low = price
                    else:
                        high = price
                else:
                    high = price
    forks()
    for stage in range(sweeps):
        if stage == 1:
            for step in range(rounds):
                if len(xy) > 870:
                    break
                prior = shortest
                cand = alter_sections(xy, edges, n, xx, ww, grid, old, std, bias, bound + 0.004, risk + increase + 0.002,
                                    bound + 0.031, reach(xy, edges) - floor, marginal(), 0.014, True)
                source = xy
                for _, links in cand[:7]:
                    z, e = simplify(source, links, n, tolerance=1.e-8)
                    accept(z, e)
                    repair(z, e, always=True)
                    pts, arc = add_forks(z, e, n)
                    scores = flow_prices(pts, arc, n, pairs)
                    z, e = anchor_fit(pts, arc, xx, ww, n, 1.0 + scores[:, 0]*92.0 + scores[:, 1]*0.7)
                    repair(z, e)
                if prior - shortest < 0.12:
                    break
        price = marginal()*(1.04, 0.90, 1.3, 1.0)[stage%4]
        loads = flow_prices(xy, edges, n, pairs)
        z, e, _ = deform(xy, edges, loads, n, xx, ww, grid, floor, price, risk + increase*0.7, steps, 428 + stage,
                      0.036/(1.0 + 0.23*stage), 230.0)
        repair(z, e)
        z, e = anchor_fit(z, e, xx, ww, n, 1.0 + flow_prices(z, e, n, pairs) @ np.array([95.0, 0.42, 0.0]))
        repair(z, e)
        if stage == 1:
            forks()
    forks()
    return dict(nodes=xy.tolist(), links=edges.tolist(), peaks=list(range(n)))


@njit
def insert_contact(out, n, x, y, ax, ay, bx, by, dx, dy, d, length, loose):
    if abs(x) > 30.0 or abs(y) > 30.0:
        return n
    along = dx*(x - ax) + dy*(y - ay)
    if along < 0.01 or (not loose and along > d - 0.01):
        return n
    tail = 0.0 if loose else math.hypot(x - bx, y - by)
    if math.hypot(x - ax, y - ay) + tail > length:
        return n
    if abs((x - ax)*dy - (y - ay)*dx) > 1.9:
        return n
    out[n, 0], out[n, 1], out[n, 2] = x, y, along
    return n + 1


@njit
def waypoints(x, ax, ay, bx, by, limit, loose):
    n = len(x)
    d = math.hypot(bx - ax, by - ay)
    dx, dy = (bx - ax)/d, (by - ay)/d
    points = np.empty((n*(n + 6) + 2, 3))
    points[0, 0], points[0, 1], points[0, 2] = ax, ay, 0.0
    h = 1
    rad = RADIUS - 0.000006
    for i in range(n):
        u, v = x[i, 0], x[i, 1]
        # One-disk projections, including a possible free terminal.
        for side in (-rad, rad):
            h = insert_contact(points, h, u + dy*side, v - dx*side, ax, ay, bx, by, dx, dy, d, limit, loose)
        for q in range(2):
            ex, ey = (ax, ay) if q == 0 else (bx, by)
            k = rad/max(1.e-12, math.hypot(ex - u, ey - v))
            h = insert_contact(points, h, u + (ex - u)*k, v + (ey - v)*k, ax, ay, bx, by, dx, dy, d, limit, loose)
        for j in range(i):
            ux, uy = x[j, 0] - u, x[j, 1] - v
            sq = ux*ux + uy*uy
            if sq < 0.000001 or sq >= 4*rad*rad:
                continue
            t = math.sqrt(rad*rad/sq - 0.25)
            for f in (-t, t):
                h = insert_contact(points, h, u + 0.5*ux + f*uy, v + 0.5*uy - f*ux, ax, ay, bx, by, dx, dy, d, limit, loose)
    if not loose:
        points[h, 0], points[h, 1], points[h, 2] = bx, by, d
        h += 1
    ids = np.argsort(points[:h, 2])
    out = np.empty((h, 3))
    count = 0
    for j in ids:
        if count > 0 and j not in (0, h - 1) and math.hypot(points[j, 0] - out[count - 1, 0], points[j, 1] - out[count - 1, 1]) < 0.01:
            continue
        out[count] = points[j]
        count += 1
    return out[:count]


@njit
def trace_section(x, w, cnt, ax, ay, bx, by, budget, loose, price, room, slots):
    """Keep several walks per endpoint, charging only first contact with a disk."""
    d = math.hypot(bx - ax, by - ay)
    none = np.empty((0, 2))
    if d < 0.025 or d > 14.0:
        return none
    limit = budget + room
    data = np.empty((62, 2))
    award = np.empty(62)
    n = 0
    for i in range(len(x)):
        if cnt[i]:
            continue
        u, v = x[i, 0], x[i, 1]
        if u < min(ax, bx) - 2.95 or u > max(ax, bx) + 2.95 or v < min(ay, by) - 2.95 or v > max(ay, by) + 2.95:
            continue
        tail = 0.0 if loose else max(0.0, math.hypot(u - bx, v - by) - RADIUS)
        if max(0.0, math.hypot(u - ax, v - ay) - RADIUS) + tail > limit:
            continue
        if abs((u - ax)*(by - ay) - (v - ay)*(bx - ax)) > 2.9*d:
            continue
        if n == 62:
            return none
        data[n, 0], data[n, 1], award[n] = u, v, w[i]*price
        n += 1
    if n < 1:
        if loose:
            z = np.empty((1, 2))
            z[0, 0], z[0, 1] = ax, ay
        else:
            z = np.empty((2, 2))
            z[0, 0], z[0, 1] = ax, ay
            z[1, 0], z[1, 1] = bx, by
        return z
    nodes = waypoints(data[:n], ax, ay, bx, by, limit, loose)
    m = len(nodes)
    if m > 430:
        return none
    prev = np.full((m, slots), -1, np.int32)
    which = np.zeros((m, slots), np.int32)
    used = np.zeros((m, slots), np.int64)
    length = np.zeros((m, slots))
    cost = np.full((m, slots), 1.e8)
    count = np.zeros(m, np.int32)
    cost[0, 0] = 0.0
    count[0] = 1
    touched = np.empty(n, np.int32)
    winner = wi = 0
    best = 0.0 if loose else 1.e8
    for t in range(1, m):
        tx, ty = nodes[t, 0], nodes[t, 1]
        residual = 0.0 if loose else math.hypot(bx - tx, by - ty)
        for j in range(t):
            if j > 0 and t < m - 1 and nodes[t, 2] - nodes[j, 2] < 0.065:
                continue
            if count[j] == 0:
                continue
            xj, yj = nodes[j, 0], nodes[j, 1]
            size = math.hypot(tx - xj, ty - yj)
            if size < 0.001 or size > 3.6 and j > 0 and t < m - 1:
                continue
            mask = hits = 0
            for k in range(n):
                if project(data[k, 0], data[k, 1], tx, ty, xj, yj)[0] <= RADIUS*RADIUS:
                    mask |= 1<<k
                    touched[hits] = k
                    hits += 1
            for q in range(count[j]):
                span = length[j, q] + size
                if span + residual > limit + 0.00001:
                    continue
                covered = used[j, q]
                value = cost[j, q] + size + 0.0006
                for h in range(hits):
                    k = touched[h]
                    if covered & (1<<k) == 0:
                        value -= award[k]
                state = covered | mask
                index = -1
                worst = -1.e8
                for h in range(count[t]):
                    if state == used[t, h]:
                        index = h
                        break
                    if cost[t, h] > worst:
                        index = h
                        worst = cost[t, h]
                else:
                    if count[t] < slots:
                        index = count[t]
                        count[t] += 1
                if value >= cost[t, index]:
                    continue
                used[t, index] = state
                length[t, index] = span
                cost[t, index] = value
                prev[t, index], which[t, index] = j, q
                if (loose or t == m - 1) and value < best:
                    winner, wi, best = t, index, value
    if not loose and winner == 0:
        return none
    z = np.empty((m, 2))
    h = m
    while winner >= 0:
        h -= 1
        z[h, 0] = nodes[winner, 0]
        z[h, 1] = nodes[winner, 1]
        winner, wi = prev[winner, wi], which[winner, wi]
    return z[h:]


def chains(xy, edges, n):
    adj = [[] for _ in xy]
    for e, (u, v) in enumerate(edges.tolist()):
        adj[u].append((v, e))
        adj[v].append((u, e))
    seen = set()
    parts = []
    for start, a in enumerate(adj):
        if start >= n and len(a) < 3:
            continue
        for to, idx in a:
            if idx in seen:
                continue
            group = []
            route = [start]
            while idx not in seen:
                seen.add(idx)
                group.append(idx)
                route.append(to)
                if to < n or len(adj[to]) != 2:
                    break
                to, idx = adj[to][int(adj[to][0][1] == idx)]
            parts.append((route, np.array(group), to >= n and len(adj[to]) == 1))
    return parts


@njit
def new_score(track, served, travel, exposure, goal, price, limit):
    """Use fixed shortest routes to bound detour while choosing paths jointly."""
    gap = goal - served
    return (track + price*(0.68*gap + 0.88*max(gap, 0.0) + 0.54*max(-gap - 0.00045, 0.0) + 1.2*max(gap - 0.004, 0.0))
            + 20.0*travel + 210.0*max(0.0, travel - 0.001) + 1300.0*max(0.0, travel - 0.005)
            + 1.55*max(0.0, exposure - limit*track))


@njit
def allocate(width, ptr, hit, features, count, w, values, goal, price, limit, seed, steps):
    """Each row of the menu replaces exactly one section, possibly with a small tree."""
    np.random.seed(seed)
    picked = width[:-1].copy()
    base = values.copy()
    best = picked.copy()
    initial = new_score(base[0], base[1], base[2], base[3], goal, price, limit)
    cost = low = initial
    for t in range(steps):
        row = np.random.randint(len(picked))
        old = picked[row]
        fresh = np.random.randint(width[row], width[row + 1])
        if fresh == old:
            continue
        change = 0.0
        for h in range(ptr[old], ptr[old + 1]):
            k = hit[h]
            count[k] -= 1
            if count[k] == 0:
                change -= w[k]
        for h in range(ptr[fresh], ptr[fresh + 1]):
            k = hit[h]
            if count[k] == 0:
                change += w[k]
            count[k] += 1
        track = base[0] + features[fresh, 0] - features[old, 0]
        travel = base[2] + features[fresh, 1] - features[old, 1]
        risk = base[3] + features[fresh, 2] - features[old, 2]
        trial = new_score(track, base[1] + change, travel, risk, goal, price, limit)
        temperature = 0.13*math.exp(-5.7*t/steps)
        if trial <= cost or np.random.random() < math.exp((cost - trial)/temperature):
            base[0], base[1], base[2], base[3] = track, base[1] + change, travel, risk
            picked[row] = fresh
            cost = trial
            if trial < low:
                low = trial
                best = picked.copy()
        else:
            for h in range(ptr[fresh], ptr[fresh + 1]):
                count[hit[h]] -= 1
            for h in range(ptr[old], ptr[old + 1]):
                count[hit[h]] += 1
    return best


def sections(xy, edges, n, absorbing):
    """Merge a trunk with branches that could be replaced by bends on that trunk."""
    if not absorbing:
        return [(seq, ids, ids, end) for seq, ids, end in chains(xy, edges, n)]
    core = core_mask(len(xy), edges, n)
    indices = np.flatnonzero(core)
    groups = chains(xy, edges[indices], n)
    adj = [[] for _ in xy]
    for i in np.flatnonzero(~core):
        a, b = edges[i]
        adj[a].append((i, b))
        adj[b].append((i, a))
    seen = set()
    result = []
    for seq, grp, end in groups:
        ids = indices[grp]
        limbs = list(seq[1:-1])
        all_ids = ids.tolist()
        while limbs:
            site = limbs.pop()
            for j, v in adj[site]:
                if j in seen:
                    continue
                seen.add(j)
                limbs.append(v)
                all_ids.append(j)
        result.append((seq, ids, np.array(all_ids), end))
    return result


def route_options(xy, edges, n, x, w, grid, flow, rate, loads, absorb, slots):
    """Propose several local detours at varying prices for service and travel."""
    groups = sections(xy, edges, n, absorb)
    if len(groups) > 520:
        return None
    lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    ptr, hits = link_masks(xy, edges, x, w, grid)
    counts = np.bincount(hits[:ptr[-1]], minlength=len(x)).astype(np.int32)
    inc = counts.copy()
    touched = []
    options = []
    pos = [0]
    measures = []
    rows = []
    for seq, main, indices, loose in groups:
        a, b = seq[0], seq[-1]
        dist = math.dist(xy[a], xy[b])
        if dist < 0.025 or dist > 14.0:
            continue
        oldhit = np.concatenate([hits[ptr[j]:ptr[j + 1]] for j in indices])
        seen, amount = np.unique(oldhit, return_counts=True)
        counts[seen] -= amount.astype(np.int32)
        lng = lengths[main].sum()
        expense = lengths[indices].sum()
        burden, bridge = flow[main[0], :2]
        cost = 1.0 + loads*burden + 0.25*bridge
        extra = min(2.0, (expense - lng)*0.66)
        best = {seen.tobytes():
            (expense, None, seen)}
        for scale in (0.0, 0.57, 0.83, 1.02, 1.25, 1.68, 2.25):
            if scale == 0.0:
                alt = xy[[a]] if loose else xy[[a, b]]
            else:
                alt = trace_section(x, w, counts, *xy[a], *xy[b], lng + extra, loose, rate*scale/cost, 1.55, slots)
                if len(alt) == 0:
                    continue
            length = np.linalg.norm(np.diff(alt, axis=0), axis=1).sum()
            if length > expense + 1.9:
                continue
            pairs = np.column_stack((np.arange(len(alt) - 1), np.arange(1, len(alt)))).astype(np.int32)
            at, cells = link_masks(alt, pairs, x, w, grid)
            served = np.unique(cells[:at[-1]])
            mark = served.tobytes()
            if mark in best and best[mark][0] <= length + 0.001:
                continue
            best[mark] = (length, alt, served)
        counts[seen] += amount.astype(np.int32)
        if len(best) == 1 and next(iter(best.values()))[1] is None:
            continue
        inc[seen] -= amount.astype(np.int32) - 1
        rows.append((indices, a, b, loose))
        options.append(None)
        touched.append(seen)
        measures.append((expense, lng*burden, lng*bridge))
        for length, alt, hits2 in best.values():
            if alt is None:
                continue
            options.append(alt)
            touched.append(hits2)
            measures.append((length, length*burden, length*bridge))
        pos.append(len(options))
    if not rows:
        return None
    offs = np.r_[0, np.cumsum([len(t) for t in touched])].astype(np.int32)
    return rows, options, (np.array(pos, np.int32), offs, np.concatenate(touched), np.array(measures)), inc


def rebuild_paths(xy, edges, n, menu, pick):
    rows, options = menu[:2]
    active = np.ones(len(edges), bool)
    nodes = xy.tolist()
    additional = []
    for idx, (indices, a, b, loose) in zip(pick, rows):
        plan = options[idx]
        if plan is None:
            continue
        active[indices] = False
        inner = plan[1:] if loose else plan[1:-1]
        seq = [a] + list(range(len(nodes), len(nodes) + len(inner)))
        if not loose:
            seq.append(b)
        nodes.extend(inner.tolist())
        additional.extend(zip(seq, seq[1:]))
    arcs = edges[active].tolist() + additional
    if not arcs:
        return xy, edges
    return simplify(np.array(nodes), np.asarray(arcs, np.int32), n, tolerance=0.00002)


def local_allowance(x, w, p, tree, ids, offsets, total):
    """Limit thinning to fragmented regions dominated by moderate densities."""
    population = np.add.reduceat(w[ids], offsets[:-1])*total
    neighbors = tree.query(x, k=5)[1][:, 1:]
    level = np.log1p(population)
    variation = np.abs(level[:, None] - level[neighbors]).mean(axis=1) @ w
    middle = w[(population >= 20000.0) & (population < 80000.0)].sum()
    near = w[cKDTree(p).query(x)[0] <= 2.0].sum()
    return unit((middle - 0.50)/0.21)*unit((variation - 0.116)/0.025)*unit((near - 0.345)/0.14)


def route_assignment(city, net, passes=4, steps=132000, slots=5, slack=0.007, exposure=0.00265, reserve=0.05, clusters=None):
    """Coordinate small path changes and recheck service on every proposed network."""
    if len(city['peaks']) < 6 or len(city['people']) > 14500 or len(net['nodes']) > 990:
        return net
    xy, edges, n, x, w, xx, ww, dist, inv, std, bias, pairs = quantities(city, net)
    if not len(xx) or ww.sum() < 1.e-6:
        return net
    grid = geometry_grid(xx)
    base, first, risk = route_quality(xy, edges, n, inv, pairs)
    tree = cKDTree(x)
    hood = tree.query_ball_point(x, 2.0, return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(r) for r in hood])]
    ids = np.array([j for a in hood for j in a], np.int32)
    def reach(z, e):
        return ww[assign_points(xx, z, e)[2] <= RADIUS**2].sum()
    def length(z, e):
        return np.linalg.norm(z[e[:, 0]] - z[e[:, 1]], axis=1).sum()
    total = sum(pt[2] for pt in city['people'])
    if clusters is None:
        fraction = local_allowance(x, w, xy[:n], tree, ids, offsets, total)
        slack += 0.008*fraction
        exposure += 0.0025*fraction
        first_seed = 1741
    else:
        fraction = clusters
        slack += 0.004*fraction
        exposure += 0.0018*fraction
        first_seed = 4712
    covered = reach(xy, edges)
    floor = max(0.0, covered - reserve*fraction) - 1.e-10
    goal = 1.0 - ww.sum() + floor
    shortest = base
    start = break_shares(xy, edges, n, base)
    masks = stop_sets(xy[:n], x, w)
    def inspect(z, e):
        nonlocal shortest, xy, edges
        if length(z, e) > shortest - 0.002 or reach(z, e) < floor:
            return
        size, ratios, bridges = route_quality(z, e, n, inv, pairs)
        if bridges > risk + exposure or not np.isfinite(ratios).all():
            return
        mat = np.tril((ratios - first)*dist, -1)
        dt = max((mat*std).sum(), (mat*bias).sum())
        if dt > slack or (np.maximum(0.0, mat)*std).sum() > slack + 0.018:
            return
        stress = masks @ (ratios - first).reshape(-1)
        if np.quantile(stress, 0.95) > slack + 0.009 or stress.max() > slack + 0.023:
            return
        cuts = break_shares(z, e, n, size)
        added = sum(max(0.0, v - start.get(key, 0.0)) for key, v in cuts.items())
        if added > exposure + 0.0009:
            return
        shortest, xy, edges = size, z, e
    if fraction > 0.0:
        for excess in (0.0, 0.006, 0.014):
            short = shortcut(xy, edges, n, xx, ww, floor - excess)
            if len(short) == len(edges):
                continue
            z, e = simplify(xy, short, n, tolerance=0.00001)
            inspect(z, e)
            z, e = relax(z, e, xx, ww, n)
            if reach(z, e) < floor:
                z, e = extend(z, e, x, w, goal, ids, offsets)
            inspect(z, e)
    for stage in range(passes):
        if len(xy) > 990:
            break
        trial = shortcut(xy, edges, n, xx, ww, floor - 0.021)
        price = np.clip((shortest - length(xy, trial))/max(0.001, reach(xy, edges) - reach(xy, trial)), 70.0, 1600.0)
        flow = flow_prices(xy, edges, n, pairs)
        seed = first_seed + stage
        menu = route_options(xy, edges, n, xx, ww, grid, flow, price, (65.0, 105.0, 30.0)[stage%3], stage%2 == 1, slots)
        if menu is None:
            continue
        data, inc = menu[2:]
        actual = ww[inc > 0].sum()
        status = np.array([shortest, actual, 0.0, (np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)*flow[:, 1]).sum()])
        seed_xy, seed_edges = xy, edges
        for scale in (0.87, 1.07, 1.32):
            pick = allocate(*data, inc.copy(), ww, status, floor, price*scale, risk + exposure*0.68, seed, steps)
            z, e = rebuild_paths(seed_xy, seed_edges, n, menu, pick)
            inspect(z, e)
            if reach(z, e) < floor:
                z, e = extend(z, e, x, w, goal, ids, offsets)
            short = shortcut(z, e, n, xx, ww, floor)
            if len(short) != len(e):
                z, e = simplify(z, short, n, tolerance=0.00001)
            inspect(z, e)
            loads = flow_prices(z, e, n, pairs)
            for toll, fee in ((0.0, 0.0), (90.0, 0.54)):
                pts, arc = anchor_fit(z, e, xx, ww, n, 1.0 + loads[:, 0]*toll + loads[:, 1]*fee)
                inspect(pts, arc)
    return dict(nodes=xy.tolist(), links=edges.tolist(), peaks=list(range(n)))


def cluster_room(city):
    """Compare core density at two origins and measure local fragmentation."""
    if len(city['people']) < 10 or len(city['people']) > 14500 or len(city['peaks']) < 6:
        return 0.0, 0.0
    t = np.asarray(city['people'], float)
    x = t[:, :2]
    tree = cKDTree(x)
    hood = tree.query_ball_point(x, 2.0, return_sorted=True)
    offsets = np.r_[0, np.cumsum([len(r) for r in hood])]
    ids = np.array([j for a in hood for j in a], np.int32)
    local = np.add.reduceat(t[ids, 2], offsets[:-1])
    near = tree.query(x, k=5)[1][:, 1:]
    levels = np.log1p(local)
    w = t[:, 2]/t[:, 2].sum()
    variation = np.abs(levels[:, None] - levels[near]).mean(axis=1) @ w
    high = w[local >= 60000.0].sum()
    dense = w[local >= 120000.0].sum()
    # A displaced center can hide a strong core in a metropolitan window.
    at = w @ x
    centered = w[np.linalg.norm(x - at, axis=1) <= 15.0].sum()
    nominal = w[np.linalg.norm(x, axis=1) <= 15.0].sum()
    displaced = unit((centered - nominal - 0.14)/0.17)
    large = unit((t[:, 2].sum()*1.e-6 - 6.0)/4.0)
    reserve = displaced*large*unit((centered - 0.44)/0.21)*unit((high - 0.5)/0.19)
    return reserve, unit((variation - 0.155)/0.02)*unit((0.42 - dense)/0.18)*unit((0.64 - high)/0.17)


def adjust_reach(city, net, passes=3, release=0.056):
    reserve, level = cluster_room(city)
    if reserve > 0.025:
        xy, edges, n, x, w, xx, ww, dist, inv, std, bias, pairs = quantities(city, net)
        initial = w[assign_points(x, xy, edges)[2] <= RADIUS**2].sum()
        goal = initial + 0.026*reserve*unit((0.805 - initial)/0.040)
        if goal <= initial + 0.0001:
            return net
        hood = cKDTree(x).query_ball_point(x, 2.0, return_sorted=True)
        offsets = np.r_[0, np.cumsum([len(r) for r in hood])]
        ids = np.array([j for a in hood for j in a], np.int32)
        z, e = extend(xy, edges, x, w, goal, ids, offsets)
        return dict(nodes=z.tolist(), links=e.tolist(), peaks=list(range(n)))
    if level < 0.06:
        return net
    out = route_assignment(city, net, passes, 140000, 5, 0.003, 0.0012, release, level)
    return out


def refine_design(city, net):
    """Refine junctions and the main loops before assigning individual paths."""
    mesh = route_assignment(city, improve_mesh(city, net))
    return adjust_reach(city, mesh)


def solve(city):
    """Design one connected network, then improve it within service limits."""
    return refine_design(city, initial_design(city))


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as source:
        city = json.load(source)
    result = solve(city)
    with open(sys.argv[2], "w", encoding="utf8") as output:
        json.dump(result, output, allow_nan=False)
