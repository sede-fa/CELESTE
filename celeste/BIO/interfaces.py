'''
Interfaces of the biomass library

Flange: port for solid biomass streams (BIO.media.Biomass). Gas ports use the CSL flange with BIO.media.Syngas.
'''
import numpy as np

from ..CSL import interfaces
from .media import Biomass

__all__ = ['Flange']


class Flange(interfaces.Flange):
    '''
    Port of a solid biomass stream. The state is molar like every CELESTE stream (n in mol/s of BIOMASS + H2O(L)
    + ASH); ``m`` is the mass flow [g/s] and ``mdot`` the same in kg/s, the unit biomass is usually given in.

    Two biomass flanges can only be connected when they carry the same feedstock.
    '''
    phase = 'Solid'

    def __init__(self, name: str, Medium: Biomass | None = None, n: float = 1, Xi=None, T: float = 298.15,
                 P: float = 1.):
        super().__init__(name, Biomass() if Medium is None else Medium, n, Xi, T, P)

    @property
    def mdot(self) -> float:
        '''Mass flow [kg/s].'''
        return self.m*1e-3

    @mdot.setter
    def mdot(self, kg_s: float) -> None:
        self.m = kg_s*1e3

    @property
    def moisture(self) -> float:
        '''Moisture content [wt% as received].'''
        return float(self.Yi[1]*100)

    @property
    def elements(self) -> dict:
        '''Atom flows [mol/s] {'C', 'H', 'O', 'N', 'S', 'Cl'} of the stream (moisture included, ash excluded).'''
        return {el: self.n*v for el, v in self.Medium.elements.items()}

    def incompatibility(self, other):
        why = super().incompatibility(other)
        if why is None and self.Medium.feedstock != other.Medium.feedstock:
            return f"different feedstocks ({self.Medium.feedstock.name} / {other.Medium.feedstock.name})"
        return why

    def pfd_view(self):
        view = super().pfd_view()
        view.add('feedstock', self.Medium.feedstock.name)
        return view
