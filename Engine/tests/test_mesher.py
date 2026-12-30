"""The built-in triangle mesher (mesher.py), used where the `triangle` package is not installed."""

import numpy as np
import pytest

pytest.importorskip("numba")
Polygon = pytest.importorskip("shapely").Polygon

from mom25d import GHz, Layout, Solver, Substrate, mesher, mm  # noqa: E402


def ring(centre, half, n):
    q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half + centre
    return np.concatenate([q[k] + (q[(k + 1) % 4] - q[k]) * (np.arange(n) / n)[:, None] for k in range(4)])


def square_with_hole(n=20):
    outer, inner = ring([0, 0], 1.0, n), ring([0.2, 0.1], 0.3, 6)
    S = [(i, (i + 1) % len(outer)) for i in range(len(outer))]
    S += [(len(outer) + i, len(outer) + (i + 1) % len(inner)) for i in range(len(inner))]
    return dict(vertices=np.concatenate([outer, inner]), segments=np.array(S), holes=np.array([[0.2, 0.1]]))


def measure(t):
    P = t["vertices"][t["triangles"]]
    a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    sides = np.sort(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
    angle = np.degrees(np.arcsin(np.clip(2 * area / (sides[:, 1] * sides[:, 2]), -1, 1)))
    return area, angle, P.mean(1)


def check_edges(t):
    """Every edge of the triangles has two of them, except the edges on a segment, which have one or two."""
    T = t["triangles"]
    edges, count = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0,
                             return_counts=True)
    given = {tuple(s) for s in t["segments"]}
    assert count.max() == 2
    assert all(tuple(e) in given for e in edges[count == 1])


@pytest.mark.parametrize("max_area", [0.02, 0.002])
def test_angles_and_areas(max_area):
    d = square_with_hole()
    t = mesher.triangulate(d, 20.0, max_area)
    area, angle, _ = measure(t)
    check_edges(t)
    np.testing.assert_array_equal(t["vertices"][:len(d["vertices"])], d["vertices"])
    assert area.min() > 0 and area.sum() == pytest.approx(4 - 0.36, rel=1e-6)
    assert area.max() <= 1.0001 * max(max_area, 0.0045)  # 0.0045: what the given outline allows
    assert angle.min() >= 19.9
    assert len(t["segments"]) == len(d["segments"])  # no points on segments


def test_without_bounds_no_points_are_added():
    d = square_with_hole()
    t = mesher.triangulate(d)
    assert len(t["vertices"]) == len(d["vertices"]) and measure(t)[0].sum() == pytest.approx(4 - 0.36, rel=1e-6)


def test_graded():
    d = square_with_hole(60)  # outline fine enough for the smallest bound
    bound = lambda c: np.where(c[:, 0] < -0.4, 0.002, 0.05)
    area, angle, centre = measure(mesher.triangulate(d, 20.0, bound))
    assert np.all(area <= 1.06 * bound(centre)) and angle.min() >= 19.9
    assert (centre[:, 0] < -0.4).sum() > 3 * (centre[:, 0] > 0.6).sum()


def test_crossing_segments_are_divided():
    V = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    t = mesher.triangulate(dict(vertices=V, segments=[[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]]))
    assert len(t["vertices"]) == 5 and len(t["triangles"]) == 4 and len(t["segments"]) == 8


def test_line_like_triangle(monkeypatch):
    """A bent line with a stub: the same S as with Triangle's mesh, within the mesh accuracy."""
    pytest.importorskip("triangle")

    def solve(backend):
        monkeypatch.setenv("MOM25D_MESHER", backend)
        lay = Layout()
        lay.add_rect(0, -0.55 * mm, 8 * mm, 0.55 * mm)
        lay.add_polygon(Polygon([(3.4 * mm, 0.55 * mm), (4.6 * mm, 0.55 * mm), (5.4 * mm, 4 * mm), (4.2 * mm, 4 * mm)]))
        lay.add_port("1", (0, 0), "-x", 1.1 * mm, 8 * mm)
        lay.add_port("2", (8 * mm, 0), "+x", 1.1 * mm, 8 * mm)
        mesh = lay.mesh(max_cell=0.6 * mm, edge_cell=0.08 * mm, kind="tri")
        sweep = Solver(mesh, Substrate(3.55, 0.508 * mm), verbose=False).sweep([3 * GHz, 9 * GHz])
        return sweep.S, mesh

    S_own, m_own = solve("own")
    S_ref, m_ref = solve("triangle")
    assert m_own.quality()[0] > 0.9 * m_ref.quality()[0]
    assert 0.8 < len(m_own.tris) / len(m_ref.tris) < 1.25
    assert np.abs(S_own - S_ref).max() < 0.01


def test_backend(monkeypatch):
    monkeypatch.setenv("MOM25D_MESHER", "gmsh")
    with pytest.raises(ValueError):
        mesher.backend()
