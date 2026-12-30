"""Skin-effect loss of copper meshed as one sheet (decision 97).

The sheet carries the current of both faces, J = J_bottom + J_top. One surface impedance on J puts all of it on one face, which is right
only for a wide line close to its ground, and its loss grows without limit with finer edge cells: J^2 ~ 1 / distance at an edge. Here:

- Two faces. D = J_bottom - J_top is twice the mean tangential H of all other currents at the sheet, for a plane at the distance h that
  of the image: the Poisson kernel of the height 2 h, P(rho) = s / (2 pi (rho^2 + s^2)^1.5) with s = 2 h, on J. D = kappa J is used with a
  kappa from the geometry only, one number per triangle: the kernel on the connected piece of copper, times mean / local value of
  sqrt(1 + 0.3 h W / (d1 d2)), about the current's profile across a strip (d1, d2 to the outline on both sides, W = d1 + d2).
  Int D^2 within 5 % for W / h from 0.3 to 30. A slab of thickness t:

      loss = 1/2 (kc / sigma) [coth(kc t / 2) J^2 + tanh(kc t / 2) D^2],   1 / (sigma t) at DC whatever D.

- Edges. In the cell next to an edge, width e, the current along it goes as 1 / sqrt(d) down to the stopping distance d0 = t / 290.8 of a
  rectangular edge (Lewin; Vainshtein). The mean of its square is ln(1 + e / d0) / (4 (sqrt(1 + d0 / e) - sqrt(d0 / e))^2) times the
  square of the mean. Where the foil is thinner than the skin depth the current spreads over delta^2 / (pi t) instead.

- Side walls. They take a part of the current: loss / (1 + 1.5 t / W), W the width of the copper there; not for foils thinner than the
  skin depth. From 2-D boundary elements, t / W up to 0.2.

Thick metal (Layout.add_thickness) has a sheet on either face and keeps its own impedance."""

import numpy as np

from . import _fast
from .constants import MU0

STOP = 1 / 290.8  # stopping distance / thickness, e^-pi / (4 pi)
PROFILE = 0.3  # current profile across a strip, see above
SIDE = 1.5  # side walls: widening of the copper / thickness
FAR = 40.0  # copper wider than this many heights over the plane, or thicknesses / SIDE, is taken as endless
IMAGES = 4  # images taken in a section between two planes


class SheetImpedance:
    """zs for the matrix fills: `basis` one value per RWG basis or a number (side walls), `gram` the loss of AssemblyGeometry.gram's
    entries [ohm]."""

    def __init__(self, basis, gram):
        self.basis, self.gram = basis, gram


def gram_loss(zs, gram):
    """Values that go to the entries (ii, jj) of the RWG block."""
    if isinstance(zs, SheetImpedance):
        return zs.gram
    ii, _, g = gram
    return (zs[ii] if np.ndim(zs) else zs) * g


def wall_values(zs, idx):
    """zs of the side-wall bases idx."""
    z = zs.basis if isinstance(zs, SheetImpedance) else zs
    return z[idx] if np.ndim(z) else z


def _rim(mesh):
    """Outline edges with the copper on their left: (triangle, a, b)."""
    v = mesh.verts
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    ccw = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 0
    T = np.where(ccw[:, None], mesh.tris, mesh.tris[:, [0, 2, 1]])
    a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
    t = np.repeat(np.arange(len(T)), 3)
    _, inv, cnt = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0, return_inverse=True, return_counts=True)
    k = cnt[inv.ravel()] == 1
    return t[k], a[k], b[k]


def _pieces(mesh):
    """Number of the connected piece of copper of each triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(mesh.tris)
    k = ~(mesh.wall | mesh.on_box)
    return connected_components(coo_matrix((np.ones(k.sum()), (mesh.tp[k], mesh.tm[k])), shape=(n, n)), directed=False)[1]


def poisson(P, s, A, B):
    """Int over the area inside the edges A -> B (on its left) of s / (2 pi (rho^2 + s^2)^1.5), at the points P with heights s."""
    P, s, A, B = (np.ascontiguousarray(x, float) for x in (P, s, A, B))
    if _fast.ENABLED:
        return _fast.poisson(P, s, A, B)
    out = np.zeros(len(P))
    for i in range(0, len(P), 256):
        a, b = A[None] - P[i:i + 256, None], B[None] - P[i:i + 256, None]
        L = np.hypot(*(B - A).T)
        t = (B - A) / L[:, None]
        p = a[..., 0] * t[:, 1] - a[..., 1] * t[:, 0]  # distance of the line, > 0: point on the left
        h = s[i:i + 256, None]
        f = 0.0
        for q, sign in ((b, 1.0), (a, -1.0)):
            u = q[..., 0] * t[:, 0] + q[..., 1] * t[:, 1]
            f = f + sign * (np.arctan2(u, np.abs(p)) - np.arctan2(h * u, np.abs(p) * np.sqrt(p * p + u * u + h * h)))
        out[i:i + 256] = (np.sign(p) * f).sum(1) / (2 * np.pi)
    return out


def _mean_profile(q):
    """Int_0^1 sqrt(1 + q / (u (1 - u))) du."""
    x = (1 - np.cos((np.arange(200) + 0.5) * np.pi / 200)) / 2
    w = np.sin((np.arange(200) + 0.5) * np.pi / 200) * np.pi / 400
    at = np.geomspace(1e-6, 1e6, 121)
    v = (np.sqrt(1 + at[:, None] / (x * (1 - x))) * w).sum(1)
    return np.where(q <= at[0], 1.0, np.interp(np.log(np.maximum(q, at[0])), np.log(at), v / np.sqrt(1 + at)) * np.sqrt(1 + q))


class SheetLoss:
    """Geometry of the loss of a solver's sheets: kappa, width of the copper and edge cells per triangle; `impedance(freq, gram)`."""

    def __init__(self, solver):
        self.stack, m = solver.stack, solver.mesh
        self.thick = dict(solver.thick)
        self.layer = m.tri_layer
        self.sheet = ~np.isin(m.tri_layer, list(self.thick)) if self.thick else np.ones(len(m.tris), bool)
        t, a, b = _rim(m)
        self._edges(m, t, a, b)
        self.kappa2, self.wide = np.zeros(len(m.tris)), np.full(len(m.tris), np.inf)  # kappa^2, width of the copper
        self._faces(m, t, a, b)

    def _edges(self, m, t, a, b):
        """width: of the edge cell a triangle belongs to (0: not at an edge); along: direction of the edge."""
        n = len(m.tris)
        self.width, self.along = np.zeros(n), np.zeros((n, 2))
        at = np.full((len(m.nodes), 2), -1)  # outline edges that start / end at a node
        at[a, 0], at[b, 1] = np.arange(len(a)), np.arange(len(a))
        near = at[m.tris].reshape(n, 6)
        own = np.full(n, -1)
        own[t] = np.arange(len(t))
        near = np.concatenate([own[:, None], near], 1)
        P, Q = m.nodes[a], m.nodes[b]
        d = Q - P
        L = np.hypot(*d.T)
        u = d / L[:, None]
        best = np.full(n, np.inf)
        for k in range(near.shape[1]):
            i = np.nonzero((near[:, k] >= 0) & self.sheet)[0]
            e = near[i, k]
            r = m.centroid[i] - P[e]
            x = np.clip((r * u[e]).sum(1), 0, L[e])
            dist = np.linalg.norm(r - x[:, None] * u[e], axis=1)
            v = m.verts[i] - P[e][:, None]
            w = np.abs(v[..., 0] * u[e][:, None, 1] - v[..., 1] * u[e][:, None, 0])  # corners' distances from the edge's line
            k2 = dist < best[i] * (1 - 1e-9)
            j = i[k2]
            best[j], self.width[j], self.along[j] = dist[k2], w[k2].max(1), u[e[k2]]

    def _faces(self, m, t, a, b):
        st, P = self.stack, m.centroid
        piece = _pieces(m)
        z = {n: st.level_z(n) for n in m.layer_names}
        facing = self._facing(m, z)
        for p in np.unique(piece[self.sheet]):
            i, e = np.nonzero(piece == p)[0], np.nonzero(piece[t] == p)[0]
            name = m.layer_names[m.tri_layer[i[0]]]
            s = st.section(name)
            A, B = m.nodes[a[e]], m.nodes[b[e]]
            lo = np.inf if s == 0 and st.bottom == "air" else z[name] - float(st.z[st.bounds[s]])
            hi = float(st.z[st.bounds[s + 1]]) - z[name] if st.section_top_pec(s) else np.inf
            k = np.zeros(len(i))
            for n in range(IMAGES if np.isfinite(lo + hi) else 1):
                for h, sign in ((lo, 1.0), (hi, -1.0)):
                    if np.isfinite(h):
                        k += sign * poisson(P[i], np.full(len(i), 2 * (h + n * (lo + hi) if n else h)), A, B)
            k = np.abs(k)
            h = np.minimum(np.full(len(i), min(lo, hi)), facing[i])
            near = np.isfinite(facing[i])  # meshed copper facing it: at least as if that were a plane
            if near.any():
                k[near] = np.maximum(k[near], poisson(P[i[near]], 2 * facing[i[near]], A, B))
            d1, d2 = self._across(P[i], A, B, FAR * np.maximum(np.where(np.isfinite(h), h, 0.0), SIDE * st.t))
            W = d1 + d2
            f = np.isfinite(h)
            q = PROFILE * h[f] * np.where(np.isfinite(W[f]), 1 / W[f], 0.0)
            shape = np.sqrt(1 + PROFILE * h[f] * (1 / d1[f] + 1 / d2[f]))
            k[f] = np.minimum(k[f] * _mean_profile(q) / shape, 1.0)
            self.kappa2[i], self.wide[i] = k**2, W

    @staticmethod
    def _across(P, A, B, reach):
        """Distances from the points P to the nearest outline edge A -> B and to the outline opposite, inf beyond reach."""
        import shapely

        S = shapely.linestrings(np.stack([A, B], 1))
        tree = shapely.STRtree(S)
        e = tree.nearest(shapely.points(P))
        u = (B - A)[e]
        L2 = (u**2).sum(1)
        x = np.clip(((P - A[e]) * u).sum(1) / L2, 0, 1)
        d = P - A[e] - x[:, None] * u
        d1 = np.maximum(np.hypot(*d.T), 1e-12)
        rays = shapely.linestrings(np.stack([P, P + d * (reach / d1)[:, None]], 1))
        i, j = tree.query(rays, predicate="intersects")
        d2 = np.full(len(P), np.inf)
        if len(i):
            np.minimum.at(d2, i, shapely.distance(shapely.points(P[i]), shapely.intersection(rays[i], S[j])))
        return d1, np.maximum(d2, 1e-12)

    def _facing(self, m, z):
        """Distance to the nearest meshed copper above or below each triangle in its section, inf: none."""
        out = np.full(len(m.tris), np.inf)
        names = m.layer_names
        used = np.unique(m.tri_layer)
        if len(used) < 2:
            return out
        import shapely

        trees = {k: shapely.STRtree(shapely.polygons(m.verts[m.tri_layer == k])) for k in used}
        pts = shapely.points(m.centroid)
        for k in used:
            i = np.nonzero(m.tri_layer == k)[0]
            for q in used:
                if q != k and self.thick.get(k) is None and self.stack.section(names[q]) == self.stack.section(names[k]):
                    hit = np.unique(trees[q].query(pts[i], predicate="intersects")[0])
                    out[i[hit]] = np.minimum(out[i[hit]], abs(z[names[q]] - z[names[k]]))
        return out

    def _gram(self, geom):
        """Per entry of geom.gram: its triangle, and the part of the current along the edge of an edge cell."""
        b, cA = geom.b, geom.cA
        X = geom.qpts[:, None, :, :] - geom.V[:, :, None, :]
        Y = np.einsum("tikd,td->tik", X, self.along)
        G = np.einsum("tk,tik,tjk->tij", geom.qw, Y, Y) * cA[:, :, None] * cA[:, None, :]
        ok = (b[:, :, None] >= 0) & (b[:, None, :] >= 0)
        return np.broadcast_to(np.arange(len(b))[:, None, None], G.shape)[ok], G[ok]

    def _thin(self, freq):
        """(skin depth [m], 1 for a foil much thinner than that ... 0 for a thick one)."""
        delta = 1 / np.sqrt(np.pi * freq * MU0 * self.stack.sigma)
        return delta, 1 / abs(np.cosh(min(self.stack.t / delta, 300.0) * (1 + 1j)))

    def edge_factor(self, freq):
        """Mean of J^2 over square of the mean J in the edge cells (1 elsewhere)."""
        t = self.stack.t
        delta, thin = self._thin(freq)
        d0 = STOP * t + thin * delta**2 / (np.pi * t)
        w = self.width > 0
        x = d0 / self.width[w]
        out = np.ones(len(self.width))
        out[w] = np.maximum(np.log1p(1 / x) / (4 * (np.sqrt(1 + x) - np.sqrt(x)) ** 2), 1.0)
        return out

    def impedance(self, freq, geom, basis):
        """SheetImpedance at freq; basis: one-face values per RWG basis or a number, for thick metal and side walls."""
        st = self.stack
        if getattr(self, "_tri", None) is None:
            self._tri, self._along = self._gram(geom)
        ii, _, g = geom.gram
        t = self._tri
        even = 0.5 * st.surface_impedance(freq, 0.5 * st.t)
        kc = np.sqrt(1j * 2 * np.pi * freq * MU0 * st.sigma)
        odd = 0.5 * kc / st.sigma * np.tanh(0.5 * kc * st.t) * st.rough_factor(freq)
        out = even * (g + (self.edge_factor(freq) - 1.0)[t] * self._along) + odd * self.kappa2[t] * g
        thin = self._thin(freq)[1]
        out /= (1 + (1 - thin) * SIDE * st.t / self.wide)[t]
        if self.thick:
            k = ~self.sheet[t]
            out[k] = basis[ii[k]] * g[k]  # thick metal: one value per basis
        return SheetImpedance(basis, out)
