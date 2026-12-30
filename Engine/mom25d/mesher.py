"""Triangle meshes of a planar outline without the `triangle` package (Shewchuk's Triangle may not be used commercially
without its author's permission and has no arm64 build), used where that package is not installed (or with
MOM25D_MESHER=own): constrained Delaunay (skeleton/delaunay.py), then points added inside until no angle is below min_angle and no area above max_area.

No point is ever put on a segment (Triangle's "YY", which the mesher of trimesh.py relies on: regions meshed one by one share
their nodes). A triangle that only a point on a segment would cure stays.

Points are added one at a time at the worst triangle's circumcentre, or nearer its shortest side where that is enough (Ungor's
off-centre). A point that would lie beyond a segment or too close to one (in its diametral lens) is not taken: that triangle
stays, too sharp or too large."""

import os

import numpy as np

BACKENDS = ("auto", "triangle", "own")


def backend():
    """"triangle" or "own": the environment variable MOM25D_MESHER, by default "auto" = Triangle where it is installed."""
    name = os.environ.get("MOM25D_MESHER", "") or "auto"
    if name not in BACKENDS:
        raise ValueError(f"MOM25D_MESHER={name!r}: one of {', '.join(BACKENDS)}")
    if name != "auto":
        return name
    import importlib.util

    return "triangle" if importlib.util.find_spec("triangle") is not None else "own"


def _noded(V, S):
    """Segments that cross are divided at the crossing, as Triangle does: (V with the crossing points, S)."""
    import shapely
    from scipy.spatial import cKDTree

    lines = shapely.get_parts(shapely.union_all(shapely.linestrings(V[S])))
    ends = [np.asarray(ln.coords) for ln in lines]
    A = np.concatenate([c[:-1] for c in ends])
    B = np.concatenate([c[1:] for c in ends])
    P = np.concatenate([A, B])
    tol = 1e-9 * max(np.ptp(V, axis=0).max(), 1e-300)
    d, k = cKDTree(V).query(P)
    new, inverse = np.unique(np.round(P[d > tol] / tol).astype(np.int64), axis=0, return_inverse=True)
    extra = np.zeros((len(new), 2))
    extra[inverse.ravel()] = P[d > tol]
    k[d > tol] = len(V) + inverse.ravel()
    S = np.stack([k[: len(A)], k[len(A):]], 1)
    return np.concatenate([V, extra]), S[S[:, 0] != S[:, 1]]


def triangulate(pslg, min_angle=0.0, max_area=None):
    """pslg: dict with vertices (n, 2), segments (k, 2) and optionally holes (h, 2), as for Triangle. max_area: a number, or a
    function of the triangles' centroids (m, 2) giving each its bound. Returns a dict with vertices (the given ones first, then
    the added ones), triangles (anticlockwise) and segments."""
    try:
        from . import _refine
    except ImportError as err:  # numba
        raise ImportError("meshing needs either the `triangle` package or numba: pip install numba") from err
    V = np.asarray(pslg["vertices"], float)
    S = np.asarray(pslg.get("segments", np.zeros((0, 2))), np.int64).reshape(-1, 2)
    holes = pslg.get("holes", ())
    try:
        return _refine.run(V, S, holes, min_angle, max_area)
    except _refine.Crossing:
        V, S = _noded(V, S)
        return _refine.run(V, S, holes, min_angle, max_area)
