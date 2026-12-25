"""Single- and multi-echelon inventory policies, fed by the forecasting engine's quantiles.

Import as ``import inventory_optimization as iopt``.
"""

from inventory_optimization import demand, fastsim, meio, newsvendor, policy, service, simulate

__all__ = ["demand", "fastsim", "meio", "newsvendor", "policy", "service", "simulate"]
__version__ = "2.0.0"
