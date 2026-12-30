"""Copper in a plane opening (decision 91): an outer-layer pour modelled as a plane, the line as a copper island of
the pour's void (a hole of the aperture region, not meshed), slot ports / slot lumped components across the
opening. Reference: the GCPW of test_gcpw.py (W 0.5561, G 0.2 mm on 0.254 mm eps 3.66) with an infinite
coplanar ground: 2-D quasi-static FD (tests/data/aperture_fd2d.py set to this cross-section, no L2) gives
Z0 46.55 ohm, eeff 2.693."""
from dataclasses import replace

import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, mm

shapely = pytest.importorskip("shapely")
from shapely.geometry import box  # noqa: E402

ER, H = 3.66, 0.254 * mm
W, G, YF = 0.5561 * mm, 0.2 * mm, 0.878 * mm


def _line(L, end="open", load=None, ports=2, width=0.3 * mm):
    """GCPW line of length L as an island of a void in the top plane L1, via fences to the ground; slot ports
    across the end gaps. end: 'open' (end gap), 'joined' (line runs into the plane), 'via' (end gap, via from
    the island to the ground), 'load' (end gap bridged by a slot lumped component `load`)."""
    st = Stackup([Dielectric(H, ER, 0.002), Dielectric(0.01 * mm, 1.0)], metals={}, top="air", planes={"L1": 1})
    lay = Layout()
    x1 = L / 2 if end == "joined" else L / 2 + G
    void = box(-L / 2 - G, -W / 2 - G, x1, W / 2 + G)
    lay.add_aperture("L1", void.difference(box(-L / 2, -W / 2, L / 2 + (G if end == "joined" else 0), W / 2)))
    X = L + 2 * mm
    for sy in (-1, 1):
        for x in np.arange(-X / 2, X / 2 + 1e-12, 1 * mm):
            lay.add_via(x, sy * YF, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="gnd")
    if end == "via":
        lay.add_via(L / 2 - 0.2 * mm, 0, drill=0.2 * mm, pad=0.25 * mm, top="L1", bottom="gnd")
    pa = lambda s: (s * (L / 2 + G + 0.05 * mm), 0)  # noqa: E731  (on the plane)
    pb = lambda s: (s * (L / 2 - 0.05 * mm), 0)  # noqa: E731  (on the line)
    lay.add_slot_port("P1", pa(-1), pb(-1), "L1", width=width)
    if ports == 2:
        lay.add_slot_port("P2", pa(1), pb(1), "L1", width=width)
    if end == "load":
        lay.add_slot_lumped("RL", pa(1), pb(1), "L1", load, width=width)
    return lay, st


def _solve(lay, st, fs):
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    return Solver(m, st, verbose=False, method="dense").sweep(np.asarray(fs) * GHz).renormalize(50.0)


def _abcd(S, z=50.0):
    s11, s12, s21, s22 = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
    return np.array([[((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21), z * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)],
                     [((1 - s11) * (1 - s22) - s12 * s21) / (2 * s21) / z, ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21)]])


def test_island_line_two_lengths_vs_fd():
    """Slot-port lines of 4 and 8 mm: passive, reciprocal, symmetric; the port-independent eeff from the two
    lengths within 1.5 % of the 2-D FD 2.693 at 11 GHz (+0.7 % with longer lines and finer meshes)."""
    fs = [3.0, 11.0]
    S4 = _solve(*_line(4 * mm), fs)
    S8 = _solve(*_line(8 * mm), fs)
    for S in (S4, S8):
        assert np.all((np.abs(S) ** 2).sum(1) < 1.0 + 1e-6)
        assert np.abs(S[:, 0, 1] - S[:, 1, 0]).max() < 1e-9
        assert np.abs(S[:, 0, 0] - S[:, 1, 1]).max() < 5e-3  # mesh asymmetry only
    for k, f in enumerate(fs):
        ev = np.linalg.eigvals(_abcd(S8[k]) @ np.linalg.inv(_abcd(S4[k])))
        k0 = 2 * np.pi * f * GHz / 299792458.0
        ee = [((-np.log(e) / (4 * mm)).imag / k0) ** 2 for e in ev]
        ee = min(ee, key=lambda x: abs(x - 2.7))
        assert abs(ee / 2.693 - 1) < (0.025 if f < 5 else 0.015), (f, ee)  # 3 GHz: 4 mm is only 0.4 rad


def test_island_terminations():
    """Open vs short ~180 deg apart; a via from the island to the ground acts like the line joined to the plane
    (plus its inductance); slot lumped 1e6 ohm = open, 1 mohm close to the joined short."""
    fs = [3.0]
    L = 6 * mm
    s = {k: _solve(*_line(L, k, ports=1), fs)[0, 0, 0] for k in ("open", "joined", "via")}
    s["R0"] = _solve(*_line(L, "load", 1e-3, ports=1), fs)[0, 0, 0]
    s["Rinf"] = _solve(*_line(L, "load", 1e6, ports=1), fs)[0, 0, 0]
    ang = lambda a, b: abs(np.degrees(np.angle(a / b)))  # noqa: E731
    assert all(abs(abs(v) - 1) < 0.01 for v in s.values())
    assert abs(ang(s["open"], s["joined"]) - 180) < 10
    assert ang(s["via"], s["joined"]) < 8
    assert ang(s["R0"], s["joined"]) < 5
    assert abs(s["Rinf"] - s["open"]) < 1e-3


def test_matched_load_and_slot_lumped_value():
    """A 47 ohm slot lumped load at the end of a short line reflects little at 3 GHz (Z0 ~ 47 ohm)."""
    S = _solve(*_line(3 * mm, "load", 47.0, ports=1), [3.0])
    assert abs(S[0, 0, 0]) < 0.08


def test_no_rwg_copper_forces_dense():
    lay, st = _line(3 * mm)
    m = lay.mesh(0.3 * mm, edge_cell=0.06 * mm, kind="tri")
    assert m.n_basis == 0 and m.n_ap > 0
    assert Solver(m, st, verbose=False).method == "dense"
    with pytest.raises(ValueError):
        Solver(m, st, verbose=False, method="hmatrix")


def test_slot_port_sees_no_voltage_of_local_loops():
    """A loop of M round a node inside the opening is the E = -grad(phi) of a phi that is zero at every copper edge: no
    voltage along a path from copper to copper. A sampled path integral left one, i.e. a false capacitance in series
    with the port (eeff 2.88 instead of 2.71 at 1 GHz, 0.7 with half the cells)."""
    lay, st = _line(4 * mm)
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    g = m.ap_groups[0]
    am = g["mesh"]
    c = m.internal_port_vectors()[g["off"]:, 0]
    assert np.abs(c).max() > 0
    n, q = am.edge_nodes[:am.n_basis].T
    d = am.centroid[am.tm] - am.centroid[am.tp]  # from T+ to T-, the direction of positive M
    e = am.nodes[q] - am.nodes[n]
    s = np.sign(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / am.edge_len  # +: counter-clockwise round n, clockwise round q
    v = np.bincount(n, s * c, len(am.nodes)) - np.bincount(q, s * c, len(am.nodes))
    on_rim = np.zeros(len(am.nodes), bool)
    ea = np.sort(np.concatenate([am.tris[:, [0, 1]], am.tris[:, [1, 2]], am.tris[:, [2, 0]]]), 1)
    u, cnt = np.unique(ea, axis=0, return_counts=True)
    on_rim[u[cnt == 1]] = True
    assert (~on_rim).sum() > 20
    assert np.abs(v[~on_rim]).max() < 1e-12 and np.abs(v[on_rim]).max() > 0.01


def test_low_frequency_and_impedance():
    """1 GHz, two lengths: eeff as at 11 GHz, Z0 from the inductance and capacitance per length within 1 % of 2-D."""
    f = 1.0
    A = [_abcd(_solve(*_line(L), [f])[0]) for L in (4 * mm, 8 * mm)]
    k0 = 2 * np.pi * f * GHz / 299792458.0
    ev = np.linalg.eigvals(A[1] @ np.linalg.inv(A[0]))
    ee = max(((-np.log(e) / (4 * mm)).imag / k0) ** 2 for e in ev)
    assert abs(ee / 2.693 - 1) < 0.015
    z = np.sqrt((A[1][0, 1] - A[0][0, 1]).imag / (A[1][1, 0] - A[0][1, 0]).imag)
    assert abs(z / 46.55 - 1) < 0.01


def test_same_line_in_meshed_copper():
    """The pour as meshed copper with gap ports: the same S up to 11 GHz with a quarter of the unknowns."""
    L, x, y, w = 4 * mm, 2 * mm + G, W / 2 + G, 2 * mm
    lay = Layout()
    lay.add_polygon(box(-L / 2, -W / 2, L / 2, W / 2), layer="L1")
    lay.add_polygon(box(-x - w, -y - w, x + w, y + w).difference(box(-x, -y, x, y)), layer="L1")
    void, st = _line(L)
    for v in void.vias:
        lay.add_via(*v.xy, drill=v.drill, pad=0.5 * mm, top="L1", bottom="gnd")
    for n, s in (("P1", -1), ("P2", 1)):
        lay.add_gap_port(n, (s * (L / 2 - 0.05 * mm), 0), (s * (x + 0.05 * mm), 0), 0.3 * mm, layer="L1")
    fs = np.array([1.0, 11.0])
    m = lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri")
    a = Solver(m, Stackup([Dielectric(H, ER, 0.002)], metals={"L1": 1}, top="air"), verbose=False).sweep(fs * GHz).renormalize(50.0)
    b = _solve(void, st, fs)
    assert np.abs(a - b).max() < 0.015
    assert void.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri").n_unknowns < 0.25 * m.n_unknowns


def _with_strip():
    """The 4 mm line with a strip on a level above it, joined to the pour by a via."""
    lay, _ = _line(4 * mm)
    st = Stackup([Dielectric(H, ER, 0.002), Dielectric(0.1 * mm, 3.0, 0.002)], metals={"T": 2}, top="air", planes={"L1": 1})
    lay.add_rect(-1 * mm, -2 * mm, 1 * mm, 2 * mm, layer="T")
    lay.add_via(0, 1.8 * mm, drill=0.2 * mm, pad=0.4 * mm, top="T", bottom="L1")
    return lay, st


def test_solver_methods_agree():
    pytest.importorskip("numba")
    lay, st = _with_strip()
    m = lay.mesh(0.25 * mm, edge_cell=0.06 * mm, kind="tri")
    S = [Solver(m, st, verbose=False, method=k).sweep([1 * GHz, 20 * GHz], interp=None).S for k in ("dense", "hmatrix", "pfft")]
    assert max(np.abs(s - S[0]).max() for s in S[1:]) < 1e-4
    assert (np.abs(S[0]) ** 2).sum(1).max() < 1.0


def test_values_viewer_and_errors(tmp_path):
    from mom25d.view3d import model_view

    lay, st = _line(3 * mm, "load", 47.0, ports=1)
    cells = dict(edge_cell=0.06 * mm, kind="tri")
    s = Solver(lay.mesh(0.3 * mm, **cells), st, verbose=False)
    a = s.sweep([3 * GHz], values={"RL": "R 100"}).S
    lay2, _ = _line(3 * mm, "load", 100.0, ports=1)
    b = Solver(lay2.mesh(0.3 * mm, **cells), st, verbose=False).sweep([3 * GHz]).S
    assert np.abs(a - b).max() < 1e-12
    page = open(model_view(s, str(tmp_path / "v.html"))).read()
    assert '"name":"P1"' in page and '"name":"RL"' in page
    with pytest.raises(ValueError, match="kind='tri'"):
        lay.mesh(0.3 * mm)  # no copper for a grid
    with pytest.raises(ValueError, match="already used"):
        lay.add_slot_port("RL", (0, 0), (0, 1 * mm), "L1")
    lay.add_slot_port("P9", (5 * mm, 5 * mm), (5 * mm, 6 * mm), "L1")
    with pytest.raises(ValueError, match="does not cross"):
        Solver(lay.mesh(0.3 * mm, **cells), st, verbose=False)


def _step(turn=0.0, deembed=True, bend=False, fence=True):
    """7 mm GCPW with 2 mm of a 0.25 mm line in the middle, slot ports at both ends, turned by `turn` degrees."""
    from shapely import affinity
    from shapely.ops import unary_union

    L, c, s = 7 * mm, np.cos(np.radians(turn)), np.sin(np.radians(turn))
    at = lambda x, y: (c * x - s * y, s * x + c * y)  # noqa: E731
    line = unary_union([box(-L / 2, -W / 2, -mm, W / 2), box(-mm, -0.125 * mm, mm, 0.125 * mm), box(mm, -W / 2, L / 2, W / 2)])
    if bend:
        line = line.union(box(-L / 2 + 0.3 * mm, 0, -L / 2 + 0.6 * mm, W / 2 + 0.1 * mm))
    lay = Layout()
    void = box(-L / 2 - G, -W / 2 - G, L / 2 + G, W / 2 + G).difference(line)
    lay.add_aperture("L1", affinity.rotate(void, turn, origin=(0, 0)))
    for y in (-YF, YF) if fence else ():
        for x in np.arange(-4.5, 4.6) * mm:
            lay.add_via(*at(x, y), drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="gnd")
    for n, e in (("P1", -1), ("P2", 1)):
        lay.add_slot_port(n, at(e * (L / 2 + G + 0.05 * mm), 0), at(e * (L / 2 - 0.05 * mm), 0), "L1", width=0.3 * mm, deembed=deembed)
    return lay, Stackup([Dielectric(H, ER, 0.002), Dielectric(0.01 * mm, 1.0)], metals={}, top="air", planes={"L1": 1})


@pytest.mark.parametrize("turn", [0.0, 30.0])
def test_deembedded_slot_ports_vs_feeds(turn):
    """Decision 94. Reference: the same line and pour as meshed copper (N 10 796) with GCPW feed ports, 50 ohm. As drawn the
    ports leave |dS| 0.08 / 0.23 / 0.55 (linear) at 3 / 10 / 20 GHz."""
    S = _solve(*_step(turn), [3.0, 10.0, 20.0])
    db, deg = 20 * np.log10(np.abs(S[:, 0, 0])), np.degrees(np.angle(S[:, 1, 0]))
    assert np.abs(db - [-24.89, -11.59, -6.83]).max() < 0.3
    assert np.abs(deg - [-42.6, -142.8, 79.2]).max() < 1.5
    assert (np.abs(S) ** 2).sum(1).max() < 1


def test_deembedded_line_is_matched():
    """4 mm of plain line: |S11| below -40 dB at its own Z0 up to 20 GHz, eeff from one length as from two."""
    f = np.array([1.0, 10.0, 20.0])
    lay, st = _line(4 * mm)
    for p in lay.internal_ports:
        p["deembed"] = True
    s = Solver(lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri"), st, verbose=False)
    r = s.sweep(f * GHz, interp=None)
    S = r.renormalize(47.3)
    assert np.abs(S[:, 0, 0]).max() < 0.01
    ee = (np.unwrap(-np.angle(S[:, 1, 0])) * 299792458.0 / (2 * np.pi * f * GHz * 4 * mm)) ** 2
    assert np.abs(ee / [2.715, 2.723, 2.750] - 1).max() < 0.004
    assert r.eeff[:, 0] == pytest.approx([2.721, 2.726, 2.745], rel=0.004)  # line data from the port's calibration
    assert r.z0_line[:, 1].real == pytest.approx([46.9, 47.2, 48.0], rel=0.01)
    z, y = s._slot_port(0, 1 * GHz)[:2]
    assert z.imag / (2 * np.pi * GHz) == pytest.approx(166e-12, rel=0.02) and y.imag / (2 * np.pi * GHz) == pytest.approx(13.2e-15, rel=0.03)


def test_what_cannot_be_deembedded():
    cells = dict(max_cell=0.3 * mm, edge_cell=0.06 * mm, kind="tri")
    for kw, text in ((dict(bend=True), "not straight"), (dict(fence=False), "no row of vias"), (dict(deembed=4 * mm), "not straight")):
        lay, st = _step(**kw)
        if not lay.vias:
            lay.add_via(4 * mm, 3 * mm, top="L1", bottom="gnd")
        with pytest.raises(ValueError, match=text):
            Solver(lay.mesh(**cells), st, verbose=False).sweep([3 * GHz])
    lay, st = _step()
    lay.internal_ports = []
    lay.add_slot_port("side", (-2 * mm, -W / 2 - G - 0.05 * mm), (-2 * mm, -W / 2 + 0.05 * mm), "L1", deembed=True)
    with pytest.raises(ValueError, match="cannot be de-embedded"):
        Solver(lay.mesh(**cells), st, verbose=False).sweep([3 * GHz])
    lay, st = _step()
    lay.add_via(-3 * mm, 0, drill=0.2 * mm, pad=0.25 * mm, top="L1", bottom="gnd")
    with pytest.raises(ValueError, match="via on the line"):
        Solver(lay.mesh(**cells), st, verbose=False).sweep([3 * GHz])


def test_transfer_between_the_planes_of_a_section():
    """Three layers of one dielectric: csch(u d); two dielectrics: the same from either side."""
    from mom25d.aperture import _facing_pair, _transfer_admittance

    k0, kr = 2 * np.pi * 10 * GHz / 299792458.0, np.array([1.0, 300.0, 5e3, 1e5]) + 1j
    u = np.sqrt(kr**2 - k0**2 * 3)
    yh, ye = _transfer_admittance(Stackup([Dielectric(t * mm, 3.0) for t in (0.1, 0.05, 0.2)], {}, "pec"), kr, k0)
    d = 0.35 * mm
    assert yh == pytest.approx(u / np.sinh(u * d), rel=1e-9) and ye == pytest.approx(3 / u / np.sinh(u * d), rel=1e-9)
    two = [Dielectric(0.1 * mm, 2.0), Dielectric(0.3 * mm, 9.0)]
    a, b = (_transfer_admittance(Stackup(s, {}, "pec"), kr, k0) for s in (two, two[::-1]))
    assert np.allclose(a, b, rtol=1e-9)
    # static limit, electrostatics between two plates: gq -> -4 / (4 pi) sum of 1 / R over the images at odd multiples of d
    p = _facing_pair(Stackup([Dielectric(d, 1.0)], {}, "pec"), 5.0, 3 * mm)
    r = np.array([0.0, 0.3, 1.0]) * mm
    im = lambda x: sum(4 / (4 * np.pi * np.hypot(x, (2 * n + 1) * d)) for n in range(200000))  # noqa: E731
    g = p.gV(r)
    assert (g[0] - g[1:]).real == pytest.approx([-(im(0.0) - im(x)) for x in r[1:]], rel=1e-3)


def test_openings_of_one_plane_see_each_other():
    """Two lines in openings of their own, given together or one by one, with equal or different cells (decision 95; before, the
    couplings of -34 / -31 dB at 5 GHz came out as -39 / -33 dB)."""
    f, L, w = np.array([5.0, 20.0]) * GHz, 6 * mm, 0.5 * mm

    def solve(how):
        lay, void = Layout(), []
        for y in (-0.6 * mm, 0.6 * mm):
            void.append(box(-L / 2 - G, y - 0.48 * mm, L / 2 + G, y + 0.48 * mm).difference(box(-L / 2, y - w / 2, L / 2, y + w / 2)))
            for s in (-1, 1):
                lay.add_slot_port(f"{y}{s}", (s * (L / 2 + 0.25 * mm), y), (s * (L / 2 - 0.05 * mm), y), "L1", width=0.3 * mm)
                for x in np.arange(-3.5, 3.6):
                    if y > 0:
                        lay.add_via(x * mm, s * 1.6 * mm, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="gnd")
        if how == "together":
            lay.add_aperture("L1", void[0].union(void[1]))
        else:
            lay.add_aperture("L1", void[0])
            lay.add_aperture("L1", void[1], **(dict(max_cell=0.1 * mm) if how == "cells" else {}))
        st = Stackup([Dielectric(H, ER, 0.002), Dielectric(0.01 * mm, 1.0)], metals={}, top="air", planes={"L1": 1})
        s = Solver(lay.mesh(0.2 * mm, edge_cell=0.05 * mm, kind="tri"), st, verbose=False)
        return s.sweep(f, interp=None).renormalize(50.0)

    S = solve("together")
    assert 20 * np.log10(np.abs(S[0, 2:, 0])) == pytest.approx([-34.2, -31.5], abs=0.5)
    assert np.abs(solve("one by one") - S).max() < 1e-9
    assert np.abs(solve("cells") - S).max() < 0.01
    lay = Layout()
    lay.add_rect(0, 0, 2 * mm, mm)
    lay.add_aperture("L1", box(0, 0, mm, mm)).add_aperture("L1", box(mm, 0, 2 * mm, mm), max_cell=0.1 * mm)
    with pytest.raises(ValueError, match="share an edge"):
        lay.mesh(0.2 * mm, edge_cell=0.05 * mm, kind="tri")


def test_openings_of_two_planes_see_each_other():
    """0.3 / 0.2 mm GCPW, 0.3 mm of eps_r 3, a second plane 0.1 mm above the ground with a slot under the line. 2-D FD (as tests/data/aperture_fd2d.py),
    Z0 [ohm] and eeff: no second plane 74.09 / 2.131, slot half-width 0.2 mm 70.34 / 2.162, 0.4 mm 73.86 / 2.132, solid 63.67 / 2.225."""
    out = []
    for half in (None, 0.2, 0.4):
        lay, L = Layout(), 2 * mm
        lay.add_aperture("L1", box(-L / 2 - G, -0.35 * mm, L / 2 + G, 0.35 * mm).difference(box(-L / 2, -0.15 * mm, L / 2, 0.15 * mm)))
        if half:
            lay.add_aperture("L2", box(-L / 2 - G, -half * mm, L / 2 + G, half * mm))
        for y in (-0.8 * mm, 0.8 * mm):
            for x in np.arange(-2, 2.1, 0.5) * mm:
                lay.add_via(x, y, drill=0.2 * mm, pad=0.4 * mm, top="L1", bottom="gnd", connect=("L2",) if half else ())
        for s in (-1, 1):
            lay.add_slot_port(f"P{s}", (s * (L / 2 + 0.25 * mm), 0), (s * (L / 2 - 0.05 * mm), 0), "L1", width=0.2 * mm, deembed=True)
        st = Stackup([Dielectric(0.1 * mm, 3.0), Dielectric(0.2 * mm, 3.0), Dielectric(0.01 * mm, 1.0)], metals={}, top="air",
                     planes={"L2": 1, "L1": 2} if half else {"L1": 2})
        r = Solver(lay.mesh(0.15 * mm, edge_cell=0.04 * mm, kind="tri"), st, verbose=False).sweep([5 * GHz])
        out.append((r.z0_line[0, 0].real, r.eeff[0, 0]))
    z, e = np.array(out).T
    assert z[0] == pytest.approx(74.09, rel=0.02)
    assert z[1:] / z[0] == pytest.approx([70.34 / 74.09, 73.86 / 74.09], abs=0.008)  # 0.85 before, as over solid copper
    assert e[1:] / e[0] == pytest.approx([2.1618 / 2.1305, 2.1323 / 2.1305], abs=0.005)


def test_copper_loss_of_a_line_in_an_opening():
    """Attenuation from two lengths against a 2-D boundary-element solution with 35 um copper, R / Rs = 2011 1/m, for the line's
    47 ohm: 1.52 against 1.53 dB/m at 1 GHz, 2.6 against 2.65 at 3 GHz; it was 0. Lossless dielectric."""
    fs, M = [1.0, 3.0], []
    for sigma in (None, 5.8e7):
        M.append([])
        for L in (3 * mm, 6 * mm):
            lay, st = _line(L)
            st = replace(st, layers=[replace(d, tand=0.0) for d in st.layers], sigma=sigma)
            M[-1].append(_solve(lay, st, fs))
    assert np.abs(1 - (np.abs(M[0][1]) ** 2).sum(1)).max() < 2e-3  # radiation only
    for k, f in enumerate(fs):
        a = []
        for S3, S6 in M:
            g = np.arccosh(0.5 * np.trace(_abcd(S6[k]) @ np.linalg.inv(_abcd(S3[k]))) + 0j)
            a.append(8.686 * g.real * np.sign(g.imag) / (3 * mm))
        ref = 8.686 * 2011 * np.sqrt(np.pi * f * GHz * 4e-7 * np.pi / 5.8e7) / (2 * 47)
        assert a[1] - a[0] == pytest.approx(ref, rel=0.06), f


def test_fields_of_openings_and_vias_on_the_copper_cancel():
    """Beyond the via at the end of a line nothing is left of the field on the ground: relative sign and size of the two parts."""
    lay, st = _line(4 * mm, "via", ports=1)
    s = Solver(lay.mesh(0.2 * mm, edge_cell=0.04 * mm, kind="tri"), replace(st, sigma=5.8e7), verbose=False, method="dense")
    x = s.sweep([1 * GHz], interp=None, keep_currents=True).currents[0][:, 0]
    loss = s.apertures()._loss
    p = np.array([[4 * mm, 0.0]])
    m = x[-s.apertures().n:] / (2j * np.pi * GHz * 4e-7 * np.pi)
    opening = -loss._charge_field(0, p, H, 0.0, H)(slice(None)) @ (loss._div(0) @ m)  # below the plane: -M
    vias = loss._via_field(p, 0.0, 0.0, H) @ x[loss.vert]
    assert np.abs(opening + vias)[1, 0] < 0.15 * np.abs(vias)[1, 0]


def test_no_opening_loss_beside_meshed_copper():
    """A section with meshed copper keeps the loss it had; the sections without get theirs. Dense and H-matrix solver agree."""
    st = Stackup([Dielectric(0.2 * mm, 3.0), Dielectric(0.2 * mm, 3.0)], {"L1": 2}, "air", planes={"L2": 1}, sigma=5.8e7)
    lay = Layout()
    lay.add_rect(-3 * mm, -0.2 * mm, 3 * mm, 0.2 * mm, layer="L1")
    lay.add_aperture("L2", box(-0.5 * mm, -0.8 * mm, 0.5 * mm, 0.8 * mm))
    for x in (-2.8 * mm, 2.8 * mm):
        lay.add_via_port(f"P{x > 0:d}", lay.add_via(x, 0, drill=0.15 * mm, pad=0.2 * mm, top="L1", bottom="L2"))
    m = lay.mesh(0.3 * mm, edge_cell=0.08 * mm, kind="tri")
    S = [Solver(m, st, verbose=False, method=k).sweep([10 * GHz], interp=None).S for k in ("dense", "hmatrix")]
    assert np.abs(S[0] - S[1]).max() < 2e-3
    s = Solver(m, st, verbose=False, method="dense")
    s.sweep([10 * GHz], interp=None)
    Q = s.apertures()._loss.Q
    n = s.apertures().n
    assert set(Q) == {True, False} and all(np.trace(q[:n, :n]) > 0 for q in Q.values())  # L2 from below, ground
