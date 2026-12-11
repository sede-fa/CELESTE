'''
Biomass feedstock: what the fuel is made of (no thermodynamics here).

A feedstock is given by its ultimate analysis (wt% of the dry fuel), its moisture (wt% of the fuel as received) and,
if measured, its higher heating value. Everything the property model needs follows from it:

    formula per mol of carbon:  C H_a O_b N_c S_d Cl_e      a = (H/M_H)/(C/M_C), ...
    HHV (if not given):         Channiwala & Parikh (2002), MJ/kg dry, wt% dry:
                                HHV = 0.3491 C + 1.1783 H + 0.1005 S - 0.1034 O - 0.0151 N - 0.0211 A

The organic (dry, ash-free) part is one pseudo-species 'BIOMASS' of one mol of carbon; moisture and ash are carried
as separate species by ``BIO.media.Biomass``.

``kind`` says what sort of biomass it is ('woody', 'herbaceous', 'algae', 'waste'). It changes no property; it gives
the default pretreatment route and the warnings of ``check()``.

References:
    [1] S.A. Channiwala, P.P. Parikh, "A unified correlation for estimating HHV of solid, liquid and gaseous fuels",
        Fuel 81 (2002) 1051-1063. Valid for C 0-92, H 0.43-25, O 0-50, N 0-5.6, S 0-94, ash 0-71 wt% dry.
    [2] IUPAC/CIAAW, standard atomic weights, abridged/conventional values (T. Prohaska et al., "Standard atomic
        weights of the elements 2021", Pure Appl. Chem. 94 (2022) 573-600).
    [3] J. Szargut, T. Styrylska, "Angenaeherte Bestimmung der Exergie von Brennstoffen", Brennstoff-Waerme-Kraft 16
        (1964) 589-596 - range of the exergy correlation used in BIO.media (O/C <= 2 by mass).
'''
from dataclasses import dataclass, field

import numpy as np

__all__ = ['Feedstock', 'KINDS', 'ATOMIC_MASS', 'channiwala_parikh_hhv']

#: g/mol, IUPAC/CIAAW conventional atomic weights [2]
ATOMIC_MASS = {'C': 12.011, 'H': 1.008, 'O': 15.999, 'N': 14.007, 'S': 32.06, 'Cl': 35.45}

#: kinds of biomass; each with its default pretreatment route (unit names of BIO.pretreatment, in order).
#: Engineering defaults (not taken from a source): chipping and drying for solid biomass, mechanical dewatering
#: before drying for algae (typically 80-90 wt% water as harvested)
KINDS = {
    'woody':      ('Chipper', 'Dryer'),
    'herbaceous': ('Chipper', 'Dryer'),
    'algae':      ('Dewatering', 'Dryer'),
    'waste':      ('Dryer',),
}


def channiwala_parikh_hhv(C, H, O, N=0.0, S=0.0, ash=0.0) -> float:
    '''Higher heating value [MJ/kg dry] from the ultimate analysis [wt% dry], Channiwala & Parikh [1], eq. as in the module docstring.'''
    return 0.3491*C + 1.1783*H + 0.1005*S - 0.1034*O - 0.0151*N - 0.0211*ash


@dataclass(frozen=True)
class Feedstock:
    '''
    A biomass feedstock.

    Parameters:
        name:     label
        C, H, O, N, S, Cl, ash: ultimate analysis [wt% of the dry fuel]. Give O=None for oxygen by difference.
        moisture: water content [wt% of the fuel as received]
        HHV:      measured higher heating value [MJ/kg dry]; None: Channiwala & Parikh correlation
        kind:     'woody', 'herbaceous', 'algae' or 'waste' (see KINDS)
        source:   where the data come from (free text)

    Properties (per mol of carbon of the organic matter, i.e. per mol of the pseudo-species BIOMASS):
        formula:  atoms {'C': 1, 'H': a, 'O': b, ...}
        mw:       molar mass [g/mol]
        HHV_mol:  higher heating value [kJ/mol]
        Y:        mass fractions of the fuel as received: organic, moisture, ash
    '''
    name: str
    C: float
    H: float
    O: float | None = None
    N: float = 0.0
    S: float = 0.0
    Cl: float = 0.0
    ash: float = 0.0
    moisture: float = 0.0
    HHV: float | None = None
    kind: str = 'woody'
    source: str = ''
    _dry: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        dry = dict(C=self.C, H=self.H, O=self.O, N=self.N, S=self.S, Cl=self.Cl, ash=self.ash)
        if dry['O'] is None:
            dry['O'] = 100.0 - sum(v for k, v in dry.items() if k != 'O')
        if min(dry.values()) < 0:
            raise ValueError(f"{self.name}: negative entry in the ultimate analysis {dry}")
        total = sum(dry.values())
        if abs(total - 100.0) > 0.5:
            raise ValueError(f"{self.name}: the ultimate analysis sums to {total:.2f} wt%, not 100 (give O=None for "
                             f"oxygen by difference)")
        if not 0 <= self.moisture < 100:
            raise ValueError(f"{self.name}: moisture must be in [0, 100) wt%")
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {list(KINDS)}")
        object.__setattr__(self, '_dry', {k: v*100.0/total for k, v in dry.items()})

    # ---- composition ---------------------------------------------------------------------------
    @property
    def dry(self) -> dict:
        '''Ultimate analysis [wt% dry], normalised to 100.'''
        return dict(self._dry)

    @property
    def daf(self) -> dict:
        '''Elemental composition of the organic matter [wt% dry, ash-free].'''
        organic = 100.0 - self._dry['ash']
        return {el: self._dry[el]*100.0/organic for el in ATOMIC_MASS}

    @property
    def formula(self) -> dict:
        '''Atoms per atom of carbon: {'C': 1, 'H': a, 'O': b, 'N': c, 'S': d, 'Cl': e}.'''
        n_C = self._dry['C']/ATOMIC_MASS['C']
        return {el: self._dry[el]/ATOMIC_MASS[el]/n_C for el in ATOMIC_MASS}

    @property
    def mw(self) -> float:
        '''Molar mass of the organic matter per mol of carbon [g/mol].'''
        return sum(n*ATOMIC_MASS[el] for el, n in self.formula.items())

    @property
    def Y(self) -> np.ndarray:
        '''Mass fractions of the fuel as received: (organic, moisture, ash).'''
        w = self.moisture/100.0
        a = self._dry['ash']/100.0
        return np.array([(1 - w)*(1 - a), w, (1 - w)*a])

    # ---- heating value -------------------------------------------------------------------------
    @property
    def HHV_dry(self) -> float:
        '''Higher heating value of the dry fuel [MJ/kg dry] (measured or Channiwala & Parikh).'''
        if self.HHV is not None:
            return self.HHV
        d = self._dry
        return channiwala_parikh_hhv(d['C'], d['H'], d['O'], d['N'], d['S'], d['ash'])

    @property
    def HHV_daf(self) -> float:
        '''Higher heating value of the organic matter [MJ/kg daf] (the ash is taken as inert).'''
        return self.HHV_dry/(1 - self._dry['ash']/100.0)

    @property
    def HHV_mol(self) -> float:
        '''Higher heating value of the organic matter per mol of carbon [kJ/mol] (MJ/kg = kJ/g).'''
        return self.HHV_daf*self.mw

    # ---- checks --------------------------------------------------------------------------------
    @property
    def route(self) -> tuple:
        '''Default pretreatment route of this kind of biomass (unit names of BIO.pretreatment).'''
        return KINDS[self.kind]

    def check(self) -> list[str]:
        '''Warnings on what the processing has to deal with (nothing is changed).'''
        out, d = [], self._dry
        # thresholds: engineering rules of thumb for when the contaminant needs its own cleaning step (no source)
        if d['N'] > 2.0:
            out.append(f"N = {d['N']:.1f} wt% dry: expect NH3 in the syngas, add a scrubber")
        if d['Cl'] > 0.1:
            out.append(f"Cl = {d['Cl']:.2f} wt% dry: expect HCl, add a scrubber")
        if d['S'] > 0.2:
            out.append(f"S = {d['S']:.2f} wt% dry: expect H2S/COS, add sulphur removal")
        if d['ash'] > 10.0:
            out.append(f"ash = {d['ash']:.1f} wt% dry: check slagging and solids handling")
        if self.moisture > 50.0:
            out.append(f"moisture = {self.moisture:.0f} wt%: dewater and dry before gasification")
        O_C = d['O']/d['C']                     # validity range of the Szargut-Styrylska correlation [3]
        if O_C > 2.0:
            out.append(f"O/C = {O_C:.2f} (mass): outside the Szargut-Styrylska exergy correlation (O/C <= 2)")
        return out

    def __repr__(self):
        f = self.formula
        formula = 'C H{H:.3f} O{O:.3f} N{N:.3f} S{S:.4f} Cl{Cl:.4f}'.format(**f)
        return (f"Feedstock({self.name!r}, kind={self.kind!r}, {formula}, ash={self._dry['ash']:.1f} wt% dry, "
                f"moisture={self.moisture:.1f} wt%, HHV={self.HHV_dry:.2f} MJ/kg dry)")
