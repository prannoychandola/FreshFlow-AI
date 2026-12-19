"""Single-period perishable inventory policy using normalized quantities."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

def target_level(q10, q50, q90, shortage_cost=3, waste_cost=1):
    if not (math.isfinite(shortage_cost) and math.isfinite(waste_cost) and shortage_cost > 0 and waste_cost > 0):
        raise ValueError("Costs must be positive and finite")
    critical = shortage_cost / (shortage_cost + waste_cost)
    # Reliable support is limited to trained quantiles; expose clamping to caller.
    return np.interp(critical, [.1, .5, .9], [q10, q50, q90]) if np.ndim(q10)==0 else (
        np.asarray(q10) + (np.asarray(q50)-q10) * np.clip((critical-.1)/.4, 0, 1)
        + (np.asarray(q90)-q50) * np.clip((critical-.5)/.4, 0, 1))

def plan(q10, q50, q90, shortage_cost=3, waste_cost=1, on_hand=0, capacity=None):
    qs = np.asarray([q10,q50,q90], dtype=float)
    if not np.isfinite(qs).all() or np.any(qs < 0) or np.any(np.diff(qs) < 0):
        raise ValueError("Quantiles must be finite, nonnegative and ordered")
    if not math.isfinite(on_hand) or on_hand < 0 or (capacity is not None and (not math.isfinite(capacity) or capacity < 0)):
        raise ValueError("Inventory and capacity must be finite and nonnegative")
    desired = float(target_level(*qs, shortage_cost, waste_cost))
    capped = min(desired, capacity) if capacity is not None else desired
    order = max(0.0, capped-on_hand)
    fractile = shortage_cost/(shortage_cost+waste_cost)
    return {"target": desired, "order": order, "after_order": on_hand+order,
            "critical_fractile": fractile, "quantile_clamped": not .1 <= fractile <= .9,
            "over_capacity": capacity is not None and on_hand > capacity,
            "capacity_limited": capacity is not None and desired > capacity}

def replay(rows: pd.DataFrame, shortage_cost=3, waste_cost=1, capacity=None):
    """Independent day-reset scenarios on clean held-out targets, no carryover or real costs."""
    clean = rows.loc[rows.clean.astype(bool)].copy()
    if clean.empty:
        raise ValueError("No observable targets in selected cohort")
    y = clean.observed.to_numpy()
    policies = {"Seasonal naive": clean.seasonal.to_numpy(),
                "Rolling mean": clean["rolling"].to_numpy(),
                "Raw-sales ML": clean.raw_ml.to_numpy(),
                "Recovered-demand ML": clean.q50.to_numpy(),
                "Quantile order policy": target_level(clean.q10.to_numpy(), clean.q50.to_numpy(), clean.q90.to_numpy(), shortage_cost,waste_cost)}
    if capacity is not None:
        policies = {k: np.minimum(v, capacity) for k,v in policies.items()}
    report = []
    for name, ordered in policies.items():
        waste, shortage = np.maximum(ordered-y, 0), np.maximum(y-ordered, 0)
        cost = waste*waste_cost + shortage*shortage_cost
        report.append({"policy": name, "n": len(y), "order": float(ordered.sum()),
                       "waste": float(waste.sum()), "shortage": float(shortage.sum()),
                       "fill_rate": float(1-shortage.sum()/y.sum()) if y.sum()>0 else None,
                       "scenario_cost": float(cost.sum()),
                       "mean_cost": float(cost.mean()), "stockout_day_rate": float((shortage>0).mean())})
    return report
