"""Single- and multi-echelon inventory policies, fed by the forecasting engine's quantiles.

Import as ``import inventory_optimization as iopt``.
"""

from inventory_optimization import demand, meio, newsvendor, policy, service, simulate

__all__ = ["demand", "meio", "newsvendor", "policy", "service", "simulate"]
__version__ = "1.0.0"
