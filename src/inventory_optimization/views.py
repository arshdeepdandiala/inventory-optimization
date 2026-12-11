"""Two views of what store demand was: recorded sales, or sales with short stock-outs filled.

Recorded sales understate demand on days the shelf was empty. The forecasting engine flags
suspected stock-outs (a zero run too long for the item's rate) and can fill them with the
item's recent rate. Runs up to 28 days are filled; longer runs are treated as the item being
off the shelf on purpose. This module reuses the engine's code, so the two repos agree on
what a stock-out is. It needs the optional dependency: ``pip install -e ".[engine]"``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from inventory_optimization.data import Network

SHORT_RUN_DAYS = 28


def short_stockouts_filled(net: Network, max_run: int = SHORT_RUN_DAYS) -> np.ndarray:
    """Demand shaped like ``net.demand`` with suspected stock-out runs <= ``max_run`` filled."""
    try:
        from demand_replenishment.quantiles import imputed_demand
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise ImportError(
            'the demand views need the forecasting engine: pip install -e ".[engine]"'
        ) from err
    out = np.empty_like(net.demand)
    for k in range(len(net.stores)):
        frame = pd.DataFrame(net.demand[:, k, :], index=net.items, columns=net.dates)
        out[:, k, :] = imputed_demand(frame, max_run=max_run).to_numpy()
    return out
