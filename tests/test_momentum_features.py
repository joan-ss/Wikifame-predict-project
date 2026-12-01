"""Protect temporal availability and article isolation of experimental predictors."""

import unittest

import numpy as np
import pandas as pd

from scripts.momentum_features import momentum_table


class MomentumFeaturesTest(unittest.TestCase):
    def test_known_growth_and_no_future_or_peer_leakage(self):
        dates = pd.date_range('2024-01-01', periods=70)
        rows = pd.DataFrame({'date': np.tile(dates, 2),
                             'page_id': np.repeat(['a', 'b'], 70),
                             'lag_1': np.r_[np.expm1(np.arange(70) / 10), np.full(70, 100.)]})
        result = momentum_table(rows)
        key = (dates[50], 'a')
        self.assertAlmostEqual(result.loc[key, 'log_growth_3d'], .3)
        self.assertAlmostEqual(result.loc[key, 'growth_acceleration_3d'], 0)
        self.assertEqual(result.loc[key, 'rising_days_7d'], 7)
        self.assertEqual(result.loc[key, 'rising_streak'], 50)
        self.assertEqual(result.loc[key, 'positive_growth_share_7d'], 1)
        self.assertEqual(result.loc[key, 'drawdown_from_max_7d'], 0)
        self.assertAlmostEqual(result.loc[key, 'weekday_log_surprise'], 1.75)
        self.assertTrue(np.isnan(result.loc[(dates[50], 'b'), 'log_surprise_z30']))
        changed = rows.copy()
        changed.loc[(changed.date > dates[50]) | changed.page_id.eq('b'), 'lag_1'] = 99999
        after = momentum_table(changed)
        pd.testing.assert_frame_equal(result.xs('a', level='page_id').loc[:dates[50]],
                                      after.xs('a', level='page_id').loc[:dates[50]])

    def test_missing_day_breaks_streak(self):
        rows = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=40),
                             'page_id': 'a', 'lag_1': np.arange(40, dtype=float)})
        rows = rows.drop(index=35)
        result = momentum_table(rows)
        self.assertTrue(np.isnan(result.loc[(pd.Timestamp('2024-02-06'), 'a'), 'rising_streak']))
        self.assertEqual(result.loc[(pd.Timestamp('2024-02-07'), 'a'), 'rising_streak'], 1)


if __name__ == '__main__':
    unittest.main()
