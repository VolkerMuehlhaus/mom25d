"""Compiled part of mesher.py: the constrained Delaunay triangulation of skeleton/delaunay.py and the points added to it."""

import numba as nb
import numpy as np

from .skeleton import delaunay as dl
from .skeleton.delaunay import _flip, _in_circle, _set, _side, _slot

FULL, DONE = 0, 1


class Crossing(ValueError):
    """Two segments cross."""


@nb.njit(cache=True)
def _measure(p, t, corner, fixed, bound, beta):
    """(how bad, kind, corner of the smallest angle) of triangle t. kind 0: good, 1: too large, 2: too sharp."""
    a, b, c = corner[t, 0], corner[t, 1], corner[t, 2]
    abx, aby = float(p[b, 0] - p[a, 0]), float(p[b, 1] - p[a, 1])
    acx, acy = float(p[c, 0] - p[a, 0]), float(p[c, 1] - p[a, 1])
    cross = abx * acy - aby * acx
    area = 0.5 * cross
    l0 = (acx - abx) ** 2 + (acy - aby) ** 2  # side opposite to corner 0
    l1 = acx * acx + acy * acy
    l2 = abx * abx + aby * aby
    m = 0 if l0 <= l1 and l0 <= l2 else 1 if l1 <= l2 else 2
    if area > bound[t]:
        return area / bound[t], 1, m
    if beta > 0 and cross > 0:
        short = min(l0, l1, l2)
        ratio = l0 * l1 * l2 / (cross * cross) / (4.0 * short)  # (circumradius / shortest side)^2
        if ratio > beta * beta and not (fixed[t, (m + 1) % 3] and fixed[t, (m + 2) % 3]):  # not an angle of the outline
            return ratio, 2, m
    return 0.0, 0, m


@nb.njit(cache=True)
def _offcentre(p, t, m, corner, beta):
    """Where to put a point for triangle t whose smallest angle is at corner m: its circumcentre, or on the way to it from
    the shortest side as far as the angle bound allows."""
    a, b, c = corner[t, 0], corner[t, 1], corner[t, 2]
    abx, aby = float(p[b, 0] - p[a, 0]), float(p[b, 1] - p[a, 1])
    acx, acy = float(p[c, 0] - p[a, 0]), float(p[c, 1] - p[a, 1])
    d = 2.0 * (abx * acy - aby * acx)
    ab2, ac2 = abx * abx + aby * aby, acx * acx + acy * acy
    x = p[a, 0] + (acy * ab2 - aby * ac2) / d
    y = p[a, 1] + (abx * ac2 - acx * ab2) / d
    if beta > 0:
        i, j = corner[t, (m + 1) % 3], corner[t, (m + 2) % 3]
        mx, my = 0.5 * (p[i, 0] + p[j, 0]), 0.5 * (p[i, 1] + p[j, 1])
        side = np.hypot(float(p[j, 0] - p[i, 0]), float(p[j, 1] - p[i, 1]))
        far = 0.95 * side * (beta + np.sqrt(beta * beta - 0.25))
        dist = np.hypot(x - mx, y - my)
        if far < dist:
            x, y = mx + (x - mx) * far / dist, my + (y - my) * far / dist
    return x, y


@nb.njit(cache=True)
def _add(p, n, t, corner, across, fixed, home, count, keep, bound, seen, stamp, stack, lens):
    """Put point n, whose place is in p, into the triangulation, searching from triangle t. False, and nothing done, if it
    lies beyond a segment, on one, on an existing point or in the lens of a segment: where the segment is seen under more
    than 180 degrees - 2 min_angle, lens being the cosine of 2 min_angle (Triangle's rule)."""
    turn = 0
    while True:
        turn += 1
        if turn > 4 * count[0]:
            return False
        out = -1
        for i in range(3):
            k = (i + turn) % 3
            if _side(p, corner[t, (k + 1) % 3], corner[t, (k + 2) % 3], n) < 0:
                out = k
                break
        if out < 0:
            break
        if fixed[t, out] or across[t, out] < 0:
            return False
        t = across[t, out]
    zeros = 0
    for k in range(3):
        if _side(p, corner[t, (k + 1) % 3], corner[t, (k + 2) % 3], n) == 0:
            zeros += 1
            if fixed[t, k]:
                return False
    if zeros > 1:  # an existing point
        return False
    # the triangles that the point will change: a segment among their sides must not have it in its circle
    stack[0] = t
    seen[t] = stamp
    top = 1
    while top:
        top -= 1
        s = stack[top]
        for k in range(3):
            a, b = corner[s, (k + 1) % 3], corner[s, (k + 2) % 3]
            if fixed[s, k]:
                ax, ay = float(p[a, 0] - p[n, 0]), float(p[a, 1] - p[n, 1])
                bx, by = float(p[b, 0] - p[n, 0]), float(p[b, 1] - p[n, 1])
                dot = ax * bx + ay * by
                if dot < 0 and dot * dot > lens * lens * (ax * ax + ay * ay) * (bx * bx + by * by):
                    return False
                continue
            u = across[s, k]
            if u >= 0 and seen[u] != stamp and _in_circle(p, corner[u, 0], corner[u, 1], corner[u, 2], n):
                seen[u] = stamp
                stack[top] = u
                top += 1
    a, b, c = corner[t, 0], corner[t, 1], corner[t, 2]
    u, v = count[0], count[0] + 1
    count[0] += 2
    na, nb_, nc = across[t, 0], across[t, 1], across[t, 2]
    fa, fb, fc = fixed[t, 0], fixed[t, 1], fixed[t, 2]
    keep[u] = keep[v] = keep[t]
    bound[u] = bound[v] = bound[t]
    _set(t, n, a, b, nc, u, v, fc, False, False, corner, across, fixed, home)
    _set(u, n, b, c, na, v, t, fa, False, False, corner, across, fixed, home)
    _set(v, n, c, a, nb_, t, u, fb, False, False, corner, across, fixed, home)
    if na >= 0:
        across[na, _slot(across[na], t)] = u
    if nb_ >= 0:
        across[nb_, _slot(across[nb_], t)] = v
    stack[0], stack[1], stack[2] = t, u, v
    top = 3
    while top:
        top -= 1
        s = stack[top]
        k = _slot(corner[s], n)
        other = across[s, k]
        if other < 0 or fixed[s, k]:
            continue
        b, c = corner[s, (k + 1) % 3], corner[s, (k + 2) % 3]
        d = corner[other, _slot(across[other], s)]
        if _side(p, b, c, n) == 0 or _in_circle(p, n, b, c, d):
            _flip(s, k, corner, across, fixed, home)
            stack[top], stack[top + 1] = s, other
            top += 2
    return True


@nb.njit(cache=True)
def _refine(p, used, corner, across, fixed, home, count, keep, bound, beta, lens):
    """Add points until no kept triangle is bad and curable, or until the arrays are full."""
    seen = np.zeros(len(corner), np.int64)
    stack = np.empty(4 * len(corner), np.int64)
    ring = len(corner) + 1
    queue = np.empty(ring, np.int64)
    waiting = np.zeros(len(corner), np.bool_)
    head, tail = 0, 0
    stamp = 0
    # the worst first
    badness = np.zeros(count[0])
    for t in range(count[0]):
        if keep[t]:
            badness[t] = _measure(p, t, corner, fixed, bound, beta)[0]
    for t in np.argsort(-badness):
        if badness[t] <= 0:
            break
        queue[tail] = t
        waiting[t] = True
        tail = (tail + 1) % ring
    while head != tail:
        t = queue[head]
        head = (head + 1) % ring
        waiting[t] = False
        how, kind, m = _measure(p, t, corner, fixed, bound, beta)
        if kind == 0:
            continue
        n = used[0]
        if n >= len(p) or count[0] + 2 > len(corner):
            return FULL
        x, y = _offcentre(p, t, m, corner, beta if kind == 2 else 0.0)
        if not (abs(x) < 4 * dl.STEPS and abs(y) < 4 * dl.STEPS):
            continue
        p[n, 0], p[n, 1] = np.int64(np.rint(x)), np.int64(np.rint(y))
        stamp += 1
        if not _add(p, n, t, corner, across, fixed, home, count, keep, bound, seen, stamp, stack, lens):
            continue
        used[0] = n + 1
        s = start = home[n]
        while True:  # the triangles round the new point
            if keep[s] and not waiting[s] and _measure(p, s, corner, fixed, bound, beta)[1]:
                queue[tail] = s
                waiting[s] = True
                tail = (tail + 1) % ring
            s = across[s, (_slot(corner[s], n) + 1) % 3]
            if s < 0 or s == start:
                break
    return DONE


def _grown(a, n):
    out = np.zeros((n,) + a.shape[1:], a.dtype)
    out[:len(a)] = a
    return out


def run(V, S, holes, min_angle, max_area):
    """mesher.triangulate after the import of numba."""
    low = V.min(0)
    unit = max(np.ptp(V, axis=0).max(), 1e-300) / dl.STEPS
    grid = np.concatenate([np.rint((V - low) / unit).astype(np.int64), dl.AROUND])
    mesh = dl._Triangles(grid)
    number = np.arange(len(grid))
    dl._insert(grid, dl._snake(grid[:-3]), number, *mesh)
    segments = number[S]
    state, at = dl._add_segments(grid, segments, *mesh)
    if state == dl.CROSSING:
        raise Crossing("segments cross")
    if state == dl.LOST:
        raise ValueError("the triangulation failed")
    corner, across, fixed, home, count = mesh
    places = np.rint((np.asarray(holes, float).reshape(-1, 2) - low) / unit)
    keep = np.zeros(len(corner), bool)
    keep[:count[0]] = dl._inside(grid, places, *mesh)
    beta = 0.5 / np.sin(np.radians(min_angle)) if min_angle else 0.0
    lens = np.cos(np.radians(2 * (min_angle or 20.0)))
    used = np.array([len(grid)])
    p = grid
    if beta or max_area is not None:
        def bounds(t):
            """Area bound [grid units] of the triangles t."""
            if max_area is None:
                return np.full(len(t), np.inf)
            if not callable(max_area):
                return np.full(len(t), max_area / unit**2)
            return np.asarray(max_area(low + unit * p[corner[t]].mean(1)), float) / unit**2

        bound = np.full(len(corner), np.inf)
        graded = callable(max_area)
        for again in range(30 if graded else 1):
            t = np.nonzero(keep[:count[0]])[0]
            bound[t] = bounds(t)
            if graded:
                # new triangles inherit the bound of the one they came from, so it goes down step by step: else a
                # large triangle near a fine place would refine all of itself that finely
                area = _area(p, corner[t])
                if again and np.all(area <= 1.05 * bound[t]):
                    break
                bound[t] = np.maximum(bound[t], area / 4)
            points = used[0]
            while _refine(p, used, corner, across, fixed, home, count, keep, bound, beta, lens) == FULL:
                if used[0] > 4_000_000:
                    raise ValueError("meshing does not come to an end: more than 4 million points")
                n = 2 * len(p) + 1000
                p, home = _grown(p, n), _grown(home, n)
                corner, across, fixed = _grown(corner, 2 * n), _grown(across, 2 * n), _grown(fixed, 2 * n)
                keep, bound = _grown(keep, 2 * n), _grown(bound, 2 * n)
            if again and used[0] == points:  # what is left cannot be cured without points on segments
                break
    tris = corner[:count[0]][keep[:count[0]]]
    edges = np.concatenate([tris[:, [k - 2, k - 1]][fixed[:count[0]][keep[:count[0]]][:, k]] for k in range(3)])
    added = low + unit * p[len(grid):used[0]]
    n = len(V)
    renumber = np.r_[np.arange(n), np.full(3, -1), np.arange(n, n + len(added))]
    return dict(vertices=np.concatenate([V, added]), triangles=renumber[tris].reshape(-1, 3),
                segments=np.unique(np.sort(renumber[edges], 1), axis=0))


def _area(p, corner):
    P = p[corner].astype(float)
    a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
