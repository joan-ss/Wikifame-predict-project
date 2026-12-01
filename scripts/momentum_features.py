"""Causal traffic dynamics: issue-day visits are available, future visits are not."""

import numpy as np
import pandas as pd


GROUPS = {
    'acceleration': ['log_growth_1d', 'log_growth_3d', 'growth_acceleration_3d'],
    'persistence': ['rising_days_7d', 'rising_streak', 'positive_growth_share_7d'],
    'surprise': ['weekday_log_surprise', 'log_surprise_z30', 'drawdown_from_max_7d'],
}


def momentum_table(history):
    views = history.pivot(index='date', columns='page_id', values='lag_1').sort_index().asfreq('D')
    logs = np.log1p(views)
    growth = logs.diff()
    valid = views.notna() & views.shift().notna()
    rising = growth.gt(0).astype(float).where(valid)
    elapsed = pd.DataFrame(np.broadcast_to(np.arange(len(views))[:, None], views.shape),
                           index=views.index, columns=views.columns)
    # Missing observations break a run; an unknown current change stays missing.
    reset = elapsed.where(~growth.gt(0)).ffill()
    streak = (elapsed - reset).where(valid)
    past = logs.shift().rolling(30)
    std = past.std().where(lambda x: x > 1e-8)
    weekday = sum(logs.shift(i) for i in (7, 14, 21, 28)) / 4
    positive = growth.clip(lower=0).rolling(7).sum()
    total = growth.abs().rolling(7).sum()
    features = {
        'log_growth_1d': growth,
        'log_growth_3d': logs.diff(3),
        'growth_acceleration_3d': logs.diff(3) - logs.diff(3).shift(3),
        'rising_days_7d': rising.rolling(7).sum(),
        'rising_streak': streak,
        'positive_growth_share_7d': positive.div(total.where(total > 0)).where(total.ne(0), 0),
        'weekday_log_surprise': logs - weekday,
        'log_surprise_z30': (logs - past.mean()).div(std),
        'drawdown_from_max_7d': logs - logs.rolling(7).max(),
    }
    keys = pd.MultiIndex.from_product([views.index, views.columns], names=['date', 'page_id'])
    return pd.DataFrame({name: value.to_numpy().ravel() for name, value in features.items()}, index=keys)
