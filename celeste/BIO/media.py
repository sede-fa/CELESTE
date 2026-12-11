'''
Media of the biomass library

1) Biomass: solid fuel as received: organic matter (pseudo-species BIOMASS, one mol of carbon), moisture (H2O(L)) and ash
2) Syngas:  NASA ideal-gas medium of the raw and cleaned gasifier gas (with H2S, NH3, COS, HCL and C6H6 as lumped tar)

Property model of Biomass (all species condensed: no mixing and no pressure term):

    BIOMASS  h = h_f + int cp dT          h_f from the HHV:  h_f = HHV + sum nu_p h_p(T0) - nu_O2 h_O2(T0)
                                          (C -> CO2, H -> H2O(L), N -> N2, S -> SO2, Cl -> HCL)
             cp = (0.1031 + 0.003867 T) kJ/kg/K        dry wood [3]
             s0 = 0.187 sum_el n_el s0_el              [4], element entropies from the NASA data [1]
             ex0 = beta LHV                            [5], O/C <= 2 (mass ratios):
                 beta = (1.0412 + 0.2160 H/C - 0.2499 O/C (1 + 0.7884 H/C) + 0.0450 N/C)/(1 - 0.3035 O/C)
    H2O(L)   NASA polynomials [1], tabulated chemical exergy [6]
    ASH      inert, properties of quartz (NASA 'SiO2(qz/crt)' [1]), chemical exergy of alpha quartz [6]

The entropy and the chemical exergy of BIOMASS come from two independent correlations, so for a unit that converts
biomass the exergy destruction differs from T0*Sgen by the inconsistency of the two (``Biomass.gouy_stodola_gap``).

References:
    [1] B.J. McBride, M.J. Zehe, S. Gordon, "NASA Glenn coefficients for calculating thermodynamic properties of
        individual species", NASA/TP-2002-211556 (2002) - the NASA-9 data of celeste.jx.nasa.
    [2] S.A. Channiwala, P.P. Parikh, Fuel 81 (2002) 1051-1063 - HHV when none is measured (BIO.feedstock).
    [3] S.L. Glass, S.L. Zelinka, "Moisture relations and physical properties of wood", ch. 4 of: Forest Products
        Laboratory, Wood Handbook - Wood as an Engineering Material, General Technical Report FPL-GTR-190, USDA
        (2010). Specific heat of dry wood, fitted for about 280-420 K; used here for any biomass.
    [4] E.H. Battley, "An empirical method for estimating the entropy of formation and the absolute entropy of
        dried microbial biomass for use in studies on the thermodynamics of microbial growth", Thermochim. Acta 326
        (1999) 7-15. Fitted on microbial biomass; the author gives errors up to about 20 %.
    [5] J. Szargut, T. Styrylska, "Angenaeherte Bestimmung der Exergie von Brennstoffen", Brennstoff-Waerme-Kraft
        16 (1964) 589-596; also J. Szargut, D.R. Morris, F.R. Steward, Exergy Analysis of Thermal, Chemical, and
        Metallurgical Processes, Hemisphere (1988).
    [6] celeste/data/Chem_exergies.csv (standard chemical exergies of Szargut et al. [5], T0 = 298.15 K, P0 = 1 bar).
'''
import numpy as np

from ..CSL import media
from ..CSL.exergy import T0, standard_chemical_exergy
from ..jx import nasa as _nasa
from .feedstock import Feedstock

__all__ = ['Biomass', 'Syngas', 'CELLULOSE', 'biomass_standard_state']

#: illustrative feedstock: pure cellulose (C6H10O5)n - composition from the stoichiometry, HHV from the correlation [2]
CELLULOSE = Feedstock('cellulose', C=44.45, H=6.22, O=None, kind='woody', source='stoichiometry of (C6H10O5)n')

_ASH_NASA = 'SiO2(qz/crt)'       # ash modelled as quartz [1] (inert: only its sensible heat matters)
_ASH_EX0 = 'SiO2'                # alpha quartz, first SiO2 entry of the exergy table [6]
_WOOD_CP = (0.1031, 0.003867)    # kJ/kg/K: cp = a + b T, T in K, dry wood [3]

# element reference states for the entropy of [4] (NASA names, entropies from [1]) and atoms per reference species
_ELEMENT_REF = {'C': ('C(gr)', 1), 'H': ('H2', 2), 'O': ('O2', 2), 'N': ('N2', 2), 'S': ('S(a)', 1), 'Cl': ('CL2', 2)}
# combustion products per atom of the element (NASA name, exergy-table name, atoms of the element in the product)
_PRODUCT = {'C': ('CO2', 'CO2', 1), 'N': ('N2', 'N2', 2), 'S': ('SO2', 'SO2', 1), 'Cl': ('HCL', 'HCl', 1)}


def _h_s(species, T):
    '''NASA h [kJ/mol] and s [kJ/mol/K] (1 bar) of the species at T.'''
    d = _nasa.nasa_data(tuple(species))
    _, h, s = _nasa.pure_props(np, T, d.a, d.T_break, d.T_lo, d.T_hi)
    return np.asarray(h, dtype=float), np.asarray(s, dtype=float)


def _ex0(name):
    if name == _ASH_EX0:
        from ..CSL.exergy import exergy_table
        return float(exergy_table()['Standard Chem Exergy kJ/mol'][_ASH_EX0].iloc[0])
    return float(standard_chemical_exergy((name,))[0])


def biomass_standard_state(fs: Feedstock) -> dict:
    '''
    Standard-state properties of the pseudo-species BIOMASS (per mol of carbon) at T0, 1 bar:

        h0   [kJ/mol]    formation enthalpy, consistent with the HHV and the NASA data of the products
        s0   [kJ/mol/K]  Battley (1999)
        ex0  [kJ/mol]    Szargut-Styrylska
        LHV, HHV [kJ/mol], beta [-], nu_O2 [mol O2/mol]
    '''
    f = fs.formula
    a, b, e = f['H'], f['O'], f['Cl']
    # complete combustion: C H_a O_b N_c S_d Cl_e + nu_O2 O2 -> CO2 + (a - e)/2 H2O(L) + c/2 N2 + d SO2 + e HCl
    nu = {'CO2': 1.0, 'H2O(L)': (a - e)/2, 'N2': f['N']/2, 'SO2': f['S'], 'HCL': e}
    nu_O2 = (2*nu['CO2'] + nu['H2O(L)'] + 2*nu['SO2'] - b)/2
    h_p, _ = _h_s(list(nu), T0)                                     # [1]
    (h_O2,), _ = _h_s(['O2'], T0)
    HHV = fs.HHV_mol                                                # measured, or [2]
    h0 = HHV + float(np.dot(list(nu.values()), h_p)) - nu_O2*h_O2

    _, s_el = _h_s([ref for ref, _ in _ELEMENT_REF.values()], T0)
    atoms = np.array([f[el]/n for el, (_, n) in _ELEMENT_REF.items()])   # mol of reference species per mol C
    s0 = 0.187*float(atoms @ s_el)                                  # Battley [4], eq. for the absolute entropy

    (h_v, h_l), _ = _h_s(['H2O', 'H2O(L)'], T0)
    LHV = HHV - nu['H2O(L)']*(h_v - h_l)
    d = fs.daf
    H_C, O_C, N_C = d['H']/d['C'], d['O']/d['C'], d['N']/d['C']
    # Szargut & Styrylska [5], solid fuels with O/C <= 2 (mass ratios, dry ash-free)
    beta = (1.0412 + 0.2160*H_C - 0.2499*O_C*(1 + 0.7884*H_C) + 0.0450*N_C)/(1 - 0.3035*O_C)
    return dict(h0=h0, s0=s0, ex0=beta*LHV, LHV=LHV, HHV=HHV, beta=beta, nu_O2=nu_O2, products=nu)


class Biomass(media.Medium_Base):
    '''
    Solid biomass as received: species BIOMASS (organic matter, one mol of carbon), H2O(L) (moisture), ASH.

    Parameters:
        feedstock: BIO.feedstock.Feedstock; defaults to CELLULOSE (illustrative)
        name:      defaults to the feedstock name
        T, P, Xi:  state; Xi defaults to the composition of the feedstock as received

    The flows of a Biomass flange are molar like every CELESTE stream (mol of BIOMASS + H2O(L) + ASH per s);
    ``flange.m`` gives the mass flow [g/s]. Moisture and ash content are mass fractions ``Yi``.
    '''
    phase = 'Solid'
    R = _nasa.R
    T0 = T0

    def __init__(self, feedstock: Feedstock | None = None, name: str | None = None, T: float = 298.15, P: float = 1.0,
                 Xi=None):
        fs = CELLULOSE if feedstock is None else feedstock
        self.feedstock = fs
        species = ['BIOMASS', 'H2O(L)', 'ASH']
        self._MWi = np.array([fs.mw, _nasa.nasa_data(('H2O(L)',)).mw[0], _nasa.nasa_data((_ASH_NASA,)).mw[0]])
        X_ref = (fs.Y/self._MWi)/np.sum(fs.Y/self._MWi)
        super().__init__(fs.name if name is None else name, species, reference_X=X_ref)
        self.Ns = 3
        self.std = biomass_standard_state(fs)
        self._other = ('H2O(L)', _ASH_NASA)
        h0_o, s0_o = _h_s(self._other, T0)
        self._h0_i = np.array([self.std['h0'], *h0_o])
        self._s0_i = np.array([self.std['s0'], *s0_o])
        self._ex0_i = np.array([self.std['ex0'], _ex0('H2O(L)'), _ex0(_ASH_EX0)])
        self._T, self._P = float(T), float(P)
        self._Xi = np.array(X_ref if Xi is None else Xi, dtype=float)
        self._calc()

    # ---- species properties --------------------------------------------------------------------
    def _calc(self):
        T = self._T
        a, b = _WOOD_CP
        m = self._MWi[0]*1e-3                                           # kg/mol
        cp_b = m*(a + b*T)
        h_b = self.std['h0'] + m*(a*(T - T0) + b/2*(T**2 - T0**2))
        s_b = self.std['s0'] + m*(a*np.log(T/T0) + b*(T - T0))
        h_o, s_o = _h_s(self._other, T)
        d = _nasa.nasa_data(self._other)
        cp_o, _, _ = _nasa.pure_props(np, T, d.a, d.T_break, d.T_lo, d.T_hi)
        self.cp_i = np.array([cp_b, *cp_o])
        self.h_i = np.array([h_b, *h_o])
        self.s_i = np.array([s_b, *s_o])
        self.g_i = self.h_i - T*self.s_i

    # ---- mixture properties (condensed species: no mixing, no pressure term) ---------------------
    @property
    def cp(self) -> float:
        return float(self.cp_i @ self._Xi)

    @property
    def h(self) -> float:
        return float(self.h_i @ self._Xi)

    @property
    def s(self) -> float:
        return float(self.s_i @ self._Xi)

    @property
    def g(self) -> float:
        return self.h - self._T*self.s

    def getMW(self) -> float:
        return float(self._MWi @ self._Xi)

    @property
    def LHVmix(self) -> float:
        '''Lower heating value [kJ/mol of stream] (organic matter only; the moisture costs its evaporation).'''
        (h_v, h_l), _ = _h_s(['H2O', 'H2O(L)'], T0)
        return float(self._Xi[0]*self.std['LHV'] - self._Xi[1]*(h_v - h_l))

    def exergy_parts(self):
        '''(physical, chemical) molar exergy [kJ/mol]: sum_i x_i [(h_i - h0_i) - T0 (s_i - s0_i)], sum_i x_i ex0_i.'''
        ex_ph = float(self._Xi @ ((self.h_i - self._h0_i) - T0*(self.s_i - self._s0_i)))
        return ex_ph, float(self._Xi @ self._ex0_i)

    def exergy(self) -> float:
        '''Molar exergy (physical + chemical) [kJ/mol].'''
        return sum(self.exergy_parts())

    @property
    def gouy_stodola_gap(self) -> float:
        '''
        Difference between the Szargut-Styrylska ex0 of BIOMASS and the ex0 that its h0, s0 imply through the combustion
        reaction and the tabulated exergies of O2 and the products [kJ/mol]: zero if the correlations agreed. A unit converting n mol/s of BIOMASS has Exdest - T0*Sgen = -n*gap.
        '''
        nu = self.std['products']
        h_p, s_p = _h_s(list(nu), T0)
        (h_O2,), (s_O2,) = _h_s(['O2'], T0)
        ex_p = np.array([_ex0(n) for n in ('CO2', 'H2O(L)', 'N2', 'SO2', 'HCl')])
        g_b = self.std['h0'] - T0*self.std['s0']
        nu_v = np.array(list(nu.values()))
        ex_cons = g_b - self.std['nu_O2']*(_ex0('O2') - (h_O2 - T0*s_O2)) + float(nu_v @ (ex_p - (h_p - T0*s_p)))
        return self.std['ex0'] - ex_cons

    # ---- transport (not modelled for solids) ---------------------------------------------------
    @property
    def rho(self) -> float:
        return float('nan')

    mu = k = Pr = rho

    # ---- state ---------------------------------------------------------------------------------
    @property
    def T(self) -> float:
        return self._T

    @T.setter
    def T(self, t):
        self._T = float(t)
        self._calc()

    @property
    def P(self) -> float:
        return self._P

    @P.setter
    def P(self, p):
        self._P = p

    @property
    def Xi(self):
        return self._Xi

    @Xi.setter
    def Xi(self, x):
        self._Xi = np.asarray(x, dtype=float)

    @property
    def Yi(self):
        return self._Xi*self._MWi/self.getMW()

    @Yi.setter
    def Yi(self, y):
        y = np.asarray(y, dtype=float)
        self.Xi = (y/self._MWi)/np.sum(y/self._MWi)

    @property
    def PTX(self):
        return self._P, self._T, self._Xi

    @PTX.setter
    def PTX(self, ptx):
        p, t, x = ptx
        self._P, self._Xi = p, np.asarray(x, dtype=float)
        if float(t) != self._T:
            self.T = t

    @property
    def elements(self) -> dict:
        '''Atoms per mol of stream {'C': ..., 'H': ..., 'O': ..., 'N': ..., 'S': ..., 'Cl': ...} (moisture included).'''
        out = {el: self._Xi[0]*n for el, n in self.feedstock.formula.items()}
        out['H'] += 2*self._Xi[1]
        out['O'] += self._Xi[1]
        return out

    def __copy__(self):
        return Biomass(self.feedstock, self.name, T=self._T, P=self._P, Xi=np.array(self._reference_X))

    def __deepcopy__(self, memo):
        return self.__copy__()

    def __repr__(self):
        return f'Biomass({self.feedstock.name!r}, species={self.species})'


class Syngas(media.Medium_NASAbase):
    '''
    Raw / cleaned gasifier gas, NASA-9 data [1], standard chemical exergies [6] (COS derived, see Chem_exergies.csv).
    The default composition is an illustrative starting value for solvers, not data from a source.
    '''
    _default_species = ['H2', 'CO', 'CO2', 'CH4', 'H2O', 'N2', 'Ar', 'H2S', 'NH3', 'COS', 'HCL', 'C6H6']
    _default_Xi = np.array([0.30, 0.25, 0.20, 0.08, 0.15, 0.01, 1e-3, 1e-4, 1e-3, 1e-5, 1e-5, 1e-3])
    _default_Xi = _default_Xi/_default_Xi.sum()
