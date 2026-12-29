"""De-embedding of slot ports at the end of a straight line in a plane opening (decision 94).

A slot port (Layout.add_slot_port) drives the line through a strap across the gap at its end. The strap and the currents
that crowd towards it are an inductance L in series with the port, the open end of the line a capacitance C behind it:
0.17 nH and 13 fF for a 0.56 mm line with a 0.3 mm strap over a 0.2 mm gap, i.e. |S11| -12 dB at 5 GHz for a matched line.
Both come from two auxiliary lines with this port at both ends, one twice as long as the other (double-delay method): with
T1, T2 their chain matrices, T1 T2^-1 T1 = G rev(G), G the port alone. That leaves one number free, which the order (L at the
port, C at the line) settles.

The auxiliary lines are cut from the layout itself: the opening from beyond the port to `reach` behind the line's end as drawn,
with its vias; from there on the cross-section and the nearest via row on each side go on unchanged."""

import dataclasses

import numpy as np

NODES = (0.067, 0.5, 0.933)  # calibration frequencies, (f / highest frequency of the sweep)^2; L and C are quadratic in f^2
SAME = 0.02  # tolerance of the cross-section along `reach`, as a fraction of the opening's width


def _cut(region, u, v0, v1):
    """Stretches [(lo, hi), ...] of the line x = u, v0 < y < v1, inside region."""
    from shapely.geometry import LineString

    g = region.intersection(LineString([(u, v0), (u, v1)]))
    parts = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "LineString" and not q.is_empty]
    return sorted((min(q.bounds[1], q.bounds[3]), max(q.bounds[1], q.bounds[3])) for q in parts)


def _polygons(g):
    from shapely.geometry import MultiPolygon

    return MultiPolygon([q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 0])


class LineEnd:
    """What the layout looks like round a slot port, in coordinates x along the line (0 at its end, > 0 along it), y across."""

    def __init__(self, layout, port):
        from shapely import affinity
        from shapely.geometry import LineString, Point, box
        from shapely.ops import unary_union

        self.port = port
        name, plane = port["name"], port["plane"]
        bad = f"slot port {name!r}: cannot be de-embedded, "
        a, b = np.asarray(port["a"], float), np.asarray(port["b"], float)
        t = (b - a) / np.linalg.norm(b - a)

        def local(g, x0=0.0):  # rotate the path onto +x with a at the origin, then shift
            m = [t[0], t[1], -t[1], t[0]]
            g = affinity.affine_transform(g, m + [-(m[0] * a[0] + m[1] * a[1]), -(m[2] * a[0] + m[3] * a[1])])
            return affinity.translate(g, -x0, 0.0)

        whole = unary_union([local(ap[2]) for ap in layout.apertures if plane in ap[:2]])
        length = float(np.linalg.norm(b - a))
        path = whole.intersection(LineString([(0, 0), (length, 0)]))
        if path.geom_type != "LineString" or path.is_empty:
            raise ValueError(bad + "its path must cross the opening once, from the plane to the end of the line")
        x0 = path.bounds[2]  # the end of the line
        if not x0 < length - 1e-9:
            raise ValueError(bad + "its point b must lie on the line")
        whole = affinity.translate(whole, -x0, 0.0)
        self.a, self.b, gap = -x0, length - x0, x0 - path.bounds[0]
        # the opening's width from the cross-section just behind the end
        far = 1.0 + np.abs(np.array(whole.bounds)).max()
        near = self._slots(whole, 0.5 * gap, far)
        if near is None:
            raise ValueError(bad + "there must be a straight line behind its point b, with a slot on both sides")
        self.v0, self.v1 = near[0][0], near[1][1]
        width = self.v1 - self.v0
        self.reach = reach = width if port["deembed"] is True else float(port["deembed"])
        for u in np.linspace(0.05, 1.0, 12) * reach:
            here = self._slots(whole, u, far)
            if here is None or np.abs(np.array(here) - np.array(near)).max() > SAME * width:
                raise ValueError(bad + f"the line is not straight and even for {reach * 1e3:.3g} mm behind its end "
                                 "(deembed=<length in m> takes less)")
        # the piece of the opening round the end, by plane; other openings only where they lie under or over it
        clip = box(-gap - reach, self.v0 - reach, reach, self.v1 + reach)
        self.openings = []
        for lo, hi, region, max_cell, edge_cell, _ in layout.apertures:
            g = _polygons(local(region, x0).intersection(clip))
            if plane in (lo, hi):
                g = _polygons(unary_union([q for q in g.geoms if q.distance(Point(-0.5 * gap, 0)) < 1e-9
                                           or q.intersects(box(0, self.v0, reach, self.v1))]))
            if not g.is_empty:
                self.openings.append(((lo, hi), g, _cut(g, reach * (1 - 1e-6), self.v0 - 2 * reach, self.v1 + 2 * reach), max_cell, edge_cell))
        # vias, and the nearest row on each side
        xy = np.array([v.xy for v in layout.vias], float).reshape(-1, 2) - a
        xy = np.c_[xy @ t - x0, xy @ [-t[1], t[0]]]
        ends = [plane in (v.top, v.bottom, *v.connect) for v in layout.vias]
        self.vias = [(tuple(p), v) for p, v, e in zip(xy, layout.vias, ends)
                     if e and -gap - reach <= p[0] <= reach and self.v0 - reach <= p[1] <= self.v1 + reach]
        if any(p[0] > 0 and self.v0 < p[1] < self.v1 for p, _ in self.vias):
            raise ValueError(bad + f"there is a via on the line within {reach * 1e3:.3g} mm of its end (deembed=<length in m> takes less)")
        self.rows, self.pitch = [], 0.0
        for side in (-1, 1):
            edge = self.v0 if side < 0 else self.v1
            d = side * (xy[:, 1] - edge) if len(xy) else np.zeros(0)
            k = np.nonzero(np.array(ends, bool) & (d > 0) & (d < 2 * width) & (xy[:, 0] > -reach) & (xy[:, 0] < 4 * reach))[0]
            if k.size:
                k = k[d[k] < d[k].min() + 0.1 * width]
            u = np.unique(np.round(xy[k, 0], 7))
            if u.size < 2:
                raise ValueError(bad + "found no row of vias beside the line, which the auxiliary lines need")
            p = float(np.median(np.diff(u)))
            i = k[np.argmin(np.abs(xy[k, 0] - 0.5 * reach))]
            self.rows.append((xy[i, 0], xy[i, 1], p, layout.vias[i]))
            self.pitch = max(self.pitch, p)

    @staticmethod
    def _slots(region, u, far):
        """The two slots beside the line at x = u: ((lo, hi), (lo, hi)), or None."""
        s = _cut(region, u, -far, far)
        lo, hi = [q for q in s if q[1] < 0], [q for q in s if q[0] > 0]
        if not lo or not hi or any(q[0] <= 0 <= q[1] for q in s):
            return None
        return lo[-1], hi[0]

    def length(self):
        """Length of the shorter auxiliary line: whole pairs of via pitches, so that both lines look alike in the middle."""
        return 2 * self.pitch * int(np.ceil(self.reach / self.pitch + 1e-9))

    def key(self):
        r = lambda x: tuple(np.round(np.ravel(x) * 1e9).astype(int))  # noqa: E731  (nm)
        o = tuple((p, r(np.sort(np.array([q for g in m.geoms for q in g.exterior.coords[:-1]]), 0)), c, e) for p, m, _, c, e in self.openings)
        v = tuple(sorted((r(p), v.drill, v.top, v.bottom) for p, v in self.vias))
        return o, v, tuple(r(q[:3]) for q in self.rows), r([self.a, self.b, self.port["width"], self.reach])

    def layout(self, L):
        """The auxiliary line of length L, the port at both ends."""
        from shapely import affinity
        from shapely.geometry import box
        from shapely.ops import unary_union

        from .mesh import Layout

        lay, e = Layout(), 1e-3 * self.reach
        mirror = lambda g: affinity.scale(g, -1, 1, origin=(0, 0))  # noqa: E731
        for (lo, hi), g, cut, max_cell, edge_cell in self.openings:
            half = affinity.translate(g, -L / 2, 0)
            go_on = [box(self.reach - L / 2 - e, c0, L / 2 - self.reach + e, c1) for c0, c1 in cut]
            whole = unary_union([half, mirror(half)] + (go_on if L / 2 > self.reach else []))
            lay.add_aperture(lo if lo == hi else (lo, hi), whole.simplify(1e-9), max_cell, edge_cell)

        def via(x, y, v):
            for s in (1, -1):
                if s > 0 or abs(x) > 1e-9:
                    lay.add_via(s * x, y, v.drill, v.pad, top=v.top, bottom=v.bottom, connect=v.connect, antipad=v.antipad)

        for (x, y), v in self.vias:
            if x < L / 2:
                via(x - L / 2, y, v)
        for u, y, p, v in self.rows:
            last = max([x for (x, yy), _ in self.vias if abs(yy - y) < 0.1 * (self.v1 - self.v0)], default=u - p * np.ceil(u / p))
            x = last + p
            while x < L / 2 + 1e-9:
                if L / 2 - x < 1e-9 or L / 2 - x > 0.5 * p - 1e-9:  # not closer than half a pitch to its mirror image
                    via(min(x - L / 2, 0.0), y, v)
                x += p
        for n, s in (("1", 1), ("2", -1)):
            lay.add_slot_port(n, (s * (self.a - L / 2), 0.0), (s * (self.b - L / 2), 0.0), self.port["plane"], width=self.port["width"])
        return lay


def chain(S, z=50.0):
    """Chain matrices (F, 2, 2) of two-ports S (F, 2, 2)."""
    a, b, c, d = S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1]
    T = np.array([[(1 + a) * (1 - d) + b * c, z * ((1 + a) * (1 + d) - b * c)], [((1 - a) * (1 - d) - b * c) / z, (1 - a) * (1 + d) + b * c]])
    return np.moveaxis(T / (2 * c), 2, 0)


def series_shunt(solver, port_end, fmax):
    """Polynomials in (f / fmax)^2 of L [H] and C [F] of a port (LineEnd)."""
    from .solver import Solver

    st = dataclasses.replace(solver.stack, sigma=None)
    f = fmax * np.sqrt(NODES)
    L, T = port_end.length(), []
    for k in (1, 2):
        m = port_end.layout(k * L).mesh(**{**solver.mesh.cells, "kind": "tri"})
        T.append(chain(Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).renormalize(50.0)))
    X = T[0] @ np.linalg.solve(T[1], T[0])  # [[1 + 2 Z Y, 2 Z (1 + Z Y)], [2 Y, 1 + 2 Z Y]]
    Y = X[:, 1, 0] / 2
    Z = X[:, 0, 1] / (1 + np.sqrt(1 + 2 * X[:, 0, 1] * Y))
    w = 2 * np.pi * f
    return np.polyfit(NODES, (Z / (1j * w)).real, 2), np.polyfit(NODES, (Y / (1j * w)).real, 2)


class SlotCalibration:
    """Series impedance and shunt admittance of the slot ports with deembed=, for sweeps up to the highest frequency so far."""

    def __init__(self, solver):
        self.ends = {k: LineEnd(solver.mesh.layout, p) for k, p in enumerate(solver.iports)
                     if p["kind"] == "slot" and p.get("deembed")}
        self.fmax, self.fit = 0.0, {}

    def __call__(self, solver, k, f):
        """(Z [ohm], Y [S]) of internal port k at f, or None."""
        if k not in self.ends:
            return None
        top = max(f, solver._fmax)
        if top > 1.001 * self.fmax:
            self.fmax, self.fit = top, {}
        if k not in self.fit:
            key = self.ends[k].key()
            same = [j for j in self.fit if self.ends[j].key() == key]
            self.fit[k] = self.fit[same[0]] if same else series_shunt(solver, self.ends[k], self.fmax)
        l, c = (np.polyval(p, (f / self.fmax) ** 2) for p in self.fit[k])
        return 2j * np.pi * f * l, 2j * np.pi * f * c
