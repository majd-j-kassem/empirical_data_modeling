"""Order-disjoint sampling and order-level calibration diagnostics."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_training_orders(raw, target, seed=42):
    if raw['Order Id'].isna().any():
        raise ValueError('Order Id must be present for every item')
    grouped = raw.groupby('Order Id')[target]
    if grouped.nunique().max() != 1:
        raise ValueError('Outcomes must agree within each order')
    labels = grouped.first()
    train, holdout = train_test_split(labels.index.to_numpy(), test_size=0.4,
                                     stratify=labels.to_numpy(), random_state=seed)
    train_idx = np.flatnonzero(raw['Order Id'].isin(train).to_numpy())
    hold_idx = np.flatnonzero(raw['Order Id'].isin(holdout).to_numpy())
    assert not set(train) & set(holdout)
    return train_idx, hold_idx


def order_view(y, p, groups):
    frame = pd.DataFrame({'order': groups, 'y': y, 'p': p})
    if frame.isna().any().any() or not frame['p'].between(0, 1).all():
        raise ValueError('Missing values or probabilities outside [0, 1]')
    if not frame['y'].isin([0, 1]).all():
        raise ValueError('Binary outcomes required')
    if frame.groupby('order')['y'].nunique().max() != 1:
        raise ValueError('Outcomes must agree within each order')
    return frame.groupby('order', sort=True).agg(y=('y', 'first'), p=('p', 'mean'))


def order_calibration_test(y, p, groups, metric, n_sim=1000, seed=42):
    """Test calibration of mean item probability for a randomly selected order.

    Orders are assumed independent; each order contributes exactly one outcome.
    This tests an order-weighted estimand, unlike the item-weighted workflow metrics.
    """
    frame = order_view(y, p, groups)
    py, pp = frame.y.to_numpy(), frame.p.to_numpy()
    rng = np.random.default_rng(seed)
    observed = metric(py, pp)
    null = np.array([metric(rng.binomial(1, pp), pp) for _ in range(n_sim)])
    return observed, float(np.percentile(null, 95)), float((1 + (null >= observed).sum()) / (n_sim + 1))
