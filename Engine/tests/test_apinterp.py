"""Blocks of plane openings made from stored fills (apinterp.py, decision 100)."""
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import box

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, _fast, mm
from mom25d.apinterp import OpeningInterp

pytestmark = pytest.mark.skipif(not _fast.ENABLED, reason="needs numba")


def model():
    """Line over openings in two planes, one above the other, stitched beside them and at one end of the line."""
    lay = Layout()
    for n in ("L2", "L3"):
        lay.add_plane(n)
    lay.add_aperture("L2", box(-1.5 * mm, -0.4 * mm, 1.5 * mm, 0.4 * mm), max_cell=0.3 * mm, edge_cell=0.12 * mm)
    lay.add_aperture("L3", box(-1.0 * mm, -0.3 * mm, 1.2 * mm, 0.4 * mm), max_cell=0.3 * mm, edge_cell=0.12 * mm)
    lay.add_rect(-2 * mm, -0.15 * mm, 2 * mm, 0.15 * mm, layer="L1")
    lay.add_via(0, 0.7 * mm, drill=0.2 * mm, pad=0.3 * mm, top="L2", bottom="L3")
    lay.add_via(1.85 * mm, 0, drill=0.15 * mm, pad=0.25 * mm, top="L1", bottom="L2")
    lay.add_via_port("P1", lay.add_via(-1.85 * mm, 0, drill=0.15 * mm, pad=0.25 * mm, top="L1", bottom="L2"))
    st = Stackup([Dielectric(0.2 * mm, 3.0, 0.002), Dielectric(0.15 * mm, 3.5, 0.004), Dielectric(0.1 * mm, 3.0, 0.002)],
                 {"L1": 3}, "air", planes={"L3": 1, "L2": 2})
    return lay.mesh(0.25 * mm, edge_cell=0.08 * mm, kind="tri"), st


@pytest.fixture(scope="module")
def layout():
    return model()


def test_kernels_tell_the_error_of_the_blocks(layout):
    """Few fills over 0.5-30 GHz; every block as computed directly, the charge-free loops too; stored fills are used again."""
    m, st = layout
    s = Solver(m, st, verbose=False, method="dense")
    ap, f = s.apertures(), np.linspace(0.5, 30, 16) * GHz
    ap.interp.plan = f
    made = [ap.blocks(x) for x in f]
    fills, summed = ap.interp.count
    assert fills <= 10 and fills + summed >= f.size and summed >= 6
    q = ap.interp
    q.off = True
    loops = np.linalg.svd(ap.geom.Cdiv.toarray())[2][-3:]
    for x, (B, Y) in zip(f, made):
        B0, Y0 = ap.blocks(x)
        assert np.abs(Y - Y0).max() < 1e-4 * np.abs(Y0).max() and abs(B - B0).max() < 1e-4 * abs(B0).max()
        a, b = loops @ Y @ loops.T, loops @ Y0 @ loops.T
        assert np.abs(a - b).max() < 3e-4 * np.abs(b).max()
    q.off, q.plan = False, f[:9]
    ap.blocks(f[3])
    assert q.count[0] == fills


@pytest.mark.parametrize("method, adaptive", [("dense", None), ("pfft", None), ("hmatrix", None), ("dense", 1e-3)])
def test_sweep_with_stored_fills(layout, method, adaptive):
    """S as with every frequency filled (`interp=None`), with copper loss."""
    m, st = layout
    f, out = np.linspace(2, 20, 61 if adaptive else 12) * GHz, []
    for interp in ("auto", None):
        s = Solver(m, replace(st, sigma=5.8e7), verbose=False, method=method)
        out.append(s.sweep(f, interp=interp, adaptive=adaptive))
        n = s.apertures().interp.count
        assert n[1] >= (1 if adaptive else 4) if interp else n == [0, 0]
    assert np.abs(out[0].S - out[1].S).max() < (1e-3 if adaptive else 1e-4)


def test_band_in_parts_and_no_memory(layout, monkeypatch):
    m, st = layout
    f = np.linspace(5, 60, 48) * GHz
    s = Solver(m, st, verbose=False, method="dense")
    ap = s.apertures()
    monkeypatch.setattr(OpeningInterp, "room", lambda self: 8 - len(self.fills))
    ap.interp.plan = f
    made = [ap.blocks(x)[1] for x in f]
    assert len(ap.interp.fills) <= 8 < ap.interp.count[0] <= 30
    ap.interp.off = True
    assert max(np.abs(Y - ap.blocks(x)[1]).max() / np.abs(Y).max() for x, Y in zip(f, made)) < 1e-4
    monkeypatch.setattr(OpeningInterp, "room", lambda self: 0)
    ap = Solver(m, st, verbose=False, method="dense")
    q = ap.apertures().interp
    q.plan = f[:9]
    for x in f[:9]:
        ap.apertures().blocks(x)
    assert q.count[1] == 0 and not q.fills and not q._cache


def test_few_frequencies_store_nothing(layout):
    m, st = layout
    s = Solver(m, st, verbose=False, method="dense")
    s.sweep([5 * GHz, 6 * GHz])
    assert not s.apertures().interp.fills
