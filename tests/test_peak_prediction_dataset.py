"""Check feature windows, calculations and absence of future information."""

import unittest
from datetime import date, timedelta
from math import exp

from scripts.build_peak_context_dataset import add_context, announced_event_days
from scripts.build_peak_prediction_dataset import dataset_rows, historical_features


class PredictionDatasetTest(unittest.TestCase):
    def setUp(self):
        self.start = date(2024, 11, 25)
        self.daily = {self.start + timedelta(days=i): i + 1 for i in range(45)}
        self.day = self.start + timedelta(days=36)

    def test_exact_windows_and_intensity_baseline(self):
        result = historical_features(self.daily, self.day)
        self.assertEqual([result[f"lag_{i}"] for i in range(1, 8)], list(range(37, 30, -1)))
        self.assertEqual(result["mean_3"], 36)
        self.assertEqual(result["mean_7"], 34)
        self.assertEqual(result["mean_30"], 22.5)
        self.assertAlmostEqual(result["peak_intensity_7"], 38 / 16.5)
        self.assertEqual(result["forecast_day_of_week"], 1)
        self.assertEqual(result["target_week_of_year"], 1)

    def test_logarithmic_trend_and_iqr(self):
        daily = {self.start + timedelta(days=i): exp(i / 10) - 1 for i in range(37)}
        result = historical_features(daily, self.day)
        self.assertAlmostEqual(result["trend_30"], 0.1)
        self.assertAlmostEqual(result["volatility_iqr_30"], 1.45)

    def test_future_changes_cannot_change_features(self):
        before = historical_features(self.daily, self.day)
        for day in self.daily:
            if day > self.day:
                self.daily[day] = 10**9
        self.assertEqual(before, historical_features(self.daily, self.day))

    def test_missing_calendar_days_are_not_bridged(self):
        del self.daily[self.day - timedelta(days=10)]
        result = historical_features(self.daily, self.day)
        self.assertEqual(result["mean_7"], 34)
        for field in ("mean_30", "trend_30", "volatility_iqr_30", "peak_intensity_7"):
            self.assertIsNone(result[field])
        self.assertIsNone(historical_features(self.daily, self.start)["lag_2"])

    def test_metadata_join_preserves_unknown_labels_and_rejects_duplicates(self):
        label = {"page_id": "a", "date": str(self.day),
                 "target_start": str(self.day + timedelta(days=1)),
                 "target_end": str(self.day + timedelta(days=7)), "peak_next_7d": ""}
        articles = {"a": dict(qid="Q1", title="Example", domain="deporte",
                              topic="fútbol", topic_type="evento")}
        result = list(dataset_rows([label], {"a": self.daily}, articles))[0]
        self.assertEqual(result["topic"], "fútbol")
        self.assertEqual(result["peak_next_7d"], "")
        self.assertNotIn("peak_start", result)
        with self.assertRaises(ValueError):
            list(dataset_rows([label, label], {"a": self.daily}, articles))
        with self.assertRaises(ValueError):
            list(dataset_rows([label], {"a": self.daily}, {}))

    def test_scheduled_event_requires_advance_announcement_and_next_seven_days(self):
        events = announced_event_days([
            dict(page_id="a", status="verificado", scheduled_date="2025-02-11",
                 announcement_date="2025-02-01"),
            dict(page_id="b", status="verificado", scheduled_date="2025-02-11",
                 announcement_date="2025-02-10"),
            dict(page_id="c", status="candidato", scheduled_date="2025-02-11",
                 announcement_date=""),
        ], {"a", "b", "c"})
        cases = [("a", "2025-02-03"), ("a", "2025-02-04"), ("a", "2025-02-11"),
                 ("b", "2025-02-09"), ("b", "2025-02-10"), ("c", "2025-02-10")]
        rows = [dict(page_id=page, date=day) for page, day in cases]
        self.assertEqual([row["scheduled_event_next_7d"] for row in add_context(rows, [], events)],
                         [None, 1, None, None, 1, None])

    def test_previous_year_uses_same_weekday_and_preserves_missing_values(self):
        labels = [
            dict(page_id="a", date="2023-03-02", peak_next_7d="1"),
            dict(page_id="b", date="2023-03-02", peak_next_7d="0"),
            dict(page_id="c", date="2023-03-02", peak_next_7d=""),
            dict(page_id="a", date="2023-03-01", peak_next_7d="0"),
        ]
        rows = [dict(page_id=page, date="2024-02-29") for page in ("a", "b", "c", "d")]
        self.assertEqual([row["peak_same_week_previous_year"] for row in add_context(rows, labels, {})],
                         ["1", "0", "", ""])


if __name__ == "__main__":
    unittest.main()
