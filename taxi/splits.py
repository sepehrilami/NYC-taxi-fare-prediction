"""Train/validation/test splits (row positions into the cleaned frame)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED


def random_split(n, fracs=(0.70, 0.15, 0.15), seed=SEED):
    """Primary split: random 70/15/15. Measures in-distribution fit (months are mixed)."""
    perm = np.random.default_rng(seed).permutation(n)
    n_tr, n_va = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    return dict(train=np.sort(perm[:n_tr]), val=np.sort(perm[n_tr:n_tr + n_va]),
                test=np.sort(perm[n_tr + n_va:]))


def temporal_split(dt, val_start="2013-07-01", test_start="2014-01-01"):
    """Secondary split: train Jan 2009 - Jun 2013, validate Jul - Dec 2013, test Jan 2014 - Jun 2015.

    It measures extrapolation in calendar time. The Sep 2012 fare change lies inside the
    training window, so this is not a test of robustness to that change.
    """
    dt = pd.Series(dt).reset_index(drop=True)
    v0, t0 = pd.Timestamp(val_start), pd.Timestamp(test_start)
    return dict(train=np.flatnonzero(dt < v0), val=np.flatnonzero((dt >= v0) & (dt < t0)),
                test=np.flatnonzero(dt >= t0))


def draft_random_split(n, seed=SEED):
    """Random 80/20 split of the 2-page draft; keeps sklearn's shuffled order so the MLP replicates."""
    tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
    return dict(train=tr, test=te)


def draft_temporal_split(dt, test_start="2014-01-01"):
    """Temporal split of the 2-page draft: train 2009-2013, test 2014-2015, no validation set."""
    dt = pd.Series(dt).reset_index(drop=True)
    t0 = pd.Timestamp(test_start)
    return dict(train=np.flatnonzero(dt < t0), test=np.flatnonzero(dt >= t0))
