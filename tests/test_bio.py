"""Biomass library (celeste.BIO): feedstock data, the solid Biomass medium and the Syngas medium."""
import copy

import numpy as np
import pytest

from celeste.BIO import feedstock, interfaces, media
from celeste.BIO.feedstock import Feedstock
from celeste.BIO.media import CELLULOSE
from celeste.CSL import interfaces as csl_interfaces
from celeste.CSL.exergy import T0
from celeste.jx import nasa

WOOD = Feedstock('beech (illustrative)', C=49.0, H=6.0, O=None, N=0.2, ash=0.8, moisture=10.0, kind='woody')


def _h(species, T=T0):
    d = nasa.nasa_data(tuple(species))
    return nasa.pure_props(np, T, d.a, d.T_break, d.T_lo, d.T_hi)[1]


# ---- feedstock ----------------------------------------------------------------------------------
def test_oxygen_by_difference_and_normalisation():
    assert WOOD.dry['O'] == pytest.approx(100 - 49.0 - 6.0 - 0.2 - 0.8)
    fs = Feedstock('x', C=50.2, H=6.1, O=43.9)                  # sums to 100.2: normalised
    assert sum(fs.dry.values()) == pytest.approx(100.0)


def test_inconsistent_analysis_is_refused():
    with pytest.raises(ValueError, match='sums to'):
        Feedstock('x', C=50, H=6, O=40)
    with pytest.raises(ValueError, match='kind'):
        Feedstock('x', C=50, H=6, kind='coal')


def test_cellulose_formula():
    f = CELLULOSE.formula                                       # (C6H10O5)n
    assert f['H'] == pytest.approx(10/6, rel=2e-3)
    assert f['O'] == pytest.approx(5/6, rel=2e-3)
    assert CELLULOSE.mw == pytest.approx(162.14/6, rel=2e-3)


def test_channiwala_parikh_and_measured_hhv():
    d = WOOD.dry
    by_hand = 0.3491*d['C'] + 1.1783*d['H'] - 0.1034*d['O'] - 0.0151*d['N'] - 0.0211*d['ash']
    assert WOOD.HHV_dry == pytest.approx(by_hand)
    assert Feedstock('m', C=49.0, H=6.0, HHV=19.5).HHV_dry == 19.5
    assert WOOD.HHV_mol == pytest.approx(WOOD.HHV_daf*WOOD.mw)


def test_mass_fractions_as_received():
    Y = WOOD.Y
    assert Y.sum() == pytest.approx(1.0)
    assert Y[1] == pytest.approx(0.10)
    assert Y[2] == pytest.approx(0.9*0.008)


def test_kind_gives_route_and_warnings():
    algae = Feedstock('algae (illustrative)', C=50, H=7, N=9, S=0.8, ash=8, moisture=85, kind='algae')
    assert algae.route == ('Dewatering', 'Dryer')
    warnings = ' '.join(algae.check())
    assert 'NH3' in warnings and 'H2S' in warnings and 'dewater' in warnings
    assert WOOD.check() == []


# ---- Biomass medium -----------------------------------------------------------------------------
def test_flange_mass_flow_and_composition():
    f = interfaces.Flange('feed', media.Biomass(WOOD))
    f.mdot = 2.0
    assert f.m == pytest.approx(2000.0)
    assert f.Yi == pytest.approx(WOOD.Y)
    assert f.moisture == pytest.approx(10.0)
    el = f.elements
    assert el['C'] == pytest.approx(f.n*f.Xi[0])
    assert el['C']*12.011 == pytest.approx(2000*WOOD.Y[0]*WOOD.daf['C']/100, rel=1e-9)


def test_formation_enthalpy_reproduces_the_hhv():
    """Complete combustion at T0 to CO2, H2O(L), N2, SO2, HCl releases exactly the HHV."""
    fs = Feedstock('s', C=48, H=6, N=1.0, S=0.3, Cl=0.2, ash=3)
    std = media.biomass_standard_state(fs)
    nu = std['products']
    h_p = _h(list(nu))
    h_O2 = _h(['O2'])[0]
    released = std['h0'] + std['nu_O2']*h_O2 - float(np.dot(list(nu.values()), h_p))
    assert released == pytest.approx(fs.HHV_mol, rel=1e-12)


def test_battley_entropy():
    f = CELLULOSE.formula
    s_el = nasa.pure_props(np, T0, *[getattr(nasa.nasa_data(('C(gr)', 'H2', 'O2')), k)
                                     for k in ('a', 'T_break', 'T_lo', 'T_hi')])[2]
    expected = 0.187*(s_el[0] + f['H']/2*s_el[1] + f['O']/2*s_el[2])
    assert media.biomass_standard_state(CELLULOSE)['s0'] == pytest.approx(expected)


def test_szargut_beta_for_wood():
    std = media.biomass_standard_state(WOOD)
    assert 1.10 < std['beta'] < 1.16                        # wood: about 1.13
    assert std['ex0'] == pytest.approx(std['beta']*std['LHV'])


def test_exergy_at_and_above_the_dead_state():
    f = interfaces.Flange('feed', media.Biomass(WOOD), T=T0, P=1.0)
    assert f.Ex_ph == pytest.approx(0.0, abs=1e-12)
    assert f.Ex == pytest.approx(f.Ex_ch)
    h0, s0 = f.h, f.s
    f.T = 360.0
    assert f.Ex_ph > 0
    assert f.Ex_ph == pytest.approx((f.h - h0) - T0*(f.s - s0))


def test_exergy_and_entropy_correlations_nearly_agree():
    """Battley entropy and Szargut exergy are independent: their inconsistency stays below 2 % of ex0."""
    for fs in (WOOD, CELLULOSE):
        b = media.Biomass(fs)
        assert abs(b.gouy_stodola_gap) < 0.02*b.std['ex0']


def test_flanges_keep_their_feedstock():
    a = interfaces.Flange('a', media.Biomass(WOOD))
    b = interfaces.Flange('b', media.Biomass(CELLULOSE))
    c = interfaces.Flange('c', media.Biomass(WOOD))
    assert a.compatible(c)
    assert 'feedstock' in a.incompatibility(b)
    m = copy.copy(a.Medium)
    assert m.feedstock is WOOD and m is not a.Medium


# ---- Syngas -------------------------------------------------------------------------------------
def test_syngas_has_exergy_and_transport_without_warnings(capsys):
    g = csl_interfaces.Flange('g', media.Syngas(), T=1100.0, P=20.0)
    assert np.isfinite(g.Ex) and np.isfinite(g.mu) and np.isfinite(g.k)
    assert sum(g.Xi) == pytest.approx(1.0)
    assert 'Warning' not in capsys.readouterr().out
