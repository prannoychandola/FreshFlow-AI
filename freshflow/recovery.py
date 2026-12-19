"""Historical-profile recovery, fitted exclusively on an initial calibration period."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class Profile:
    shares: np.ndarray
    median: float
    upper: float
    clean_days: int

class DemandRecovery:
    def fit(self, meta: pd.DataFrame, sales: np.ndarray, unavailable: np.ndarray, prior=None):
        if len(meta) == 0:
            raise ValueError("Empty calibration data")
        clean = ~unavailable.any(axis=1)
        if prior is None:
            pool = sales[clean].sum(axis=0) + 0.01
            if not clean.any():
                raise ValueError("No clean calibration days")
            global_shares = pool / pool.sum()
            global_totals = sales[clean].sum(axis=1)
            fallback_median = float(np.median(global_totals))
            fallback_upper = float(np.quantile(global_totals, .95))
        else:
            global_shares, fallback_median, fallback_upper = prior
        self.prior = (global_shares, fallback_median, fallback_upper)
        self.profiles: dict[str, Profile] = {}
        for key, indices in meta.groupby("series", sort=False).indices.items():
            idx = indices[clean[indices]]
            observed = sales[idx]
            totals = observed.sum(axis=1)
            # Five normalized pseudo-days shrink sparse series toward a pooled profile.
            counts = observed.sum(axis=0) if len(idx) else np.zeros(sales.shape[1])
            prior_strength = max(0.5, 5 * (float(totals.mean()) if len(idx) else fallback_median))
            shares = counts + prior_strength * global_shares
            median = float(np.median(totals)) if len(idx) else fallback_median
            upper = float(np.quantile(totals, .95)) if len(idx) else fallback_upper
            self.profiles[str(key)] = Profile(shares / shares.sum(), median, upper, len(idx))
        return self

    def transform(self, meta: pd.DataFrame, sales: np.ndarray, unavailable: np.ndarray) -> np.ndarray:
        totals = sales.sum(axis=1)
        out = totals.copy()
        for key, indices in meta.groupby("series", sort=False).indices.items():
            p = self.profiles[str(key)]
            s, u = sales[indices], unavailable[indices]
            clear = ~u
            coverage = clear @ p.shares
            clear_sales = (s * clear).sum(axis=1)
            scale = np.divide(clear_sales, coverage, out=np.full(len(indices), p.median), where=coverage >= .20)
            # Cap extrapolated scale using calibration, never reduce what was actually sold.
            scale = np.minimum(scale, max(.5, 3 * p.upper))
            added = (np.maximum(scale[:, None] * p.shares - s, 0) * u).sum(axis=1)
            out[indices] = totals[indices] + added
        return out

def masked_recovery(meta, sales, unavailable, recovery, seed=42):
    """Mask contiguous hours on clean held-out days; real lost demand remains unknown."""
    mask = ~unavailable.any(axis=1)
    clean_meta = meta.loc[mask].reset_index(drop=True)
    clean_sales = sales[mask].copy()
    if not len(clean_sales):
        raise ValueError("No clean held-out days")
    rng = np.random.default_rng(seed)
    hidden = np.zeros_like(clean_sales, dtype=bool)
    for i in range(len(clean_sales)):
        # Preserve opening hours and censor a contiguous tail/middle block.
        length = int(rng.integers(3, 9))
        start = int(rng.integers(0, clean_sales.shape[1] - length + 1))
        hidden[i, start:start + length] = True
    censored = clean_sales.copy()
    censored[hidden] = 0
    recovered = recovery.transform(clean_meta, censored, hidden)
    truth = clean_sales.sum(axis=1)
    naive = censored.sum(axis=1)
    return truth, naive, recovered
