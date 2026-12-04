'''
Biomass library: biomass feedstocks, gasification and syngas cleaning, built on the standard library (CSL).

    from celeste.BIO import feedstock, media, interfaces

    wood = feedstock.Feedstock('beech', C=49.0, H=6.0, O=None, N=0.2, ash=0.8, moisture=10, kind='woody')
    feed = interfaces.Flange('feed', media.Biomass(wood), T=298.15, P=1.0)
    feed.mdot = 1.0                       # kg/s as received
    feed.Ex, feed.LHV                     # kJ/mol

Nothing in CSL imports this package.
'''
from . import feedstock, media, interfaces
from .feedstock import Feedstock

__all__ = ['feedstock', 'media', 'interfaces', 'Feedstock']
