"""Check the dates and article boundaries of the new risk predictors."""

import unittest

import numpy as np
import pandas as pd

from scripts.peak_risk_features import daily_risk_features, peer_features


class PeakRiskFeaturesTest(unittest.TestCase):
    def test_prior_year_features_use_the_seven_equivalent_target_days(self):
        dates = pd.date_range("2023-01-01", periods=460)
        views = pd.DataFrame({"a": 100.0}, index=dates)
        issue = pd.Timestamp("2024-03-01")
        start = issue - pd.Timedelta(weeks=52) + pd.Timedelta(days=1)
        views.loc[start, "a"] = 400
        views.loc[start + pd.Timedelta(days=9), "a"] = 500

        result = daily_risk_features(views)
        self.assertEqual(result["prior_year_target_peak_count"].loc[issue, "a"], 1)
        self.assertEqual(result["prior_year_nearby_peak_count"].loc[issue, "a"], 2)
        self.assertEqual(result["prior_year_target_max_threshold_ratio"].loc[issue, "a"], 2)

        changed = views.copy()
        changed.loc[changed.index > issue, "a"] = 10_000
        after = daily_risk_features(changed)
        for name in result:
            pd.testing.assert_frame_equal(result[name].loc[:issue], after[name].loc[:issue])

    def test_day_state_and_peer_signals_use_each_articles_own_traffic(self):
        dates = pd.date_range("2024-01-01", periods=40)
        views = pd.DataFrame({"a": 100.0, "b": 200.0, "c": 300.0}, index=dates)
        views.iloc[-2:, 0] = [230, 400]
        result = daily_risk_features(views)
        latest = dates[-1]
        self.assertEqual(result["views_to_peak_threshold"].loc[latest, "a"], 2)
        self.assertEqual(result["days_since_peak"].loc[latest, "a"], 1)
        self.assertEqual(result["high_days_7d"].loc[latest, "a"], 2)
        articles = pd.DataFrame({"page_id": ["a", "b", "c"], "domain": ["x", "x", "x"],
                                 "topic": ["one", "one", "two"]})
        peers = peer_features(result["views_to_peak_threshold"], articles)
        np.testing.assert_allclose(peers["topic_peer_max_ratio"].loc[latest], [0.5, 2, np.nan])
        np.testing.assert_allclose(peers["domain_peer_mean_ratio"].loc[latest], [0.5, 1.25, 1.25])


if __name__ == "__main__":
    unittest.main()
