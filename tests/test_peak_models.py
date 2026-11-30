"""Check validation threshold selection and isolation of model inputs."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.build_peak_context_dataset import CONTEXT_FIELDS
from scripts.build_peak_prediction_dataset import FEATURES
from scripts.compare_peak_threshold_features import THRESHOLD_FEATURES, add_threshold_features
from scripts.train_peak_models import (best_threshold, build_pipeline, fit_candidate,
                                      metrics, predictor_columns)


class PeakModelsTest(unittest.TestCase):
    def frame(self):
        rows = []
        for i in range(24):
            row = {field: i % 5 for field in FEATURES}
            row.update(domain="a" if i < 12 else "b", topic="known", topic_type="event",
                       peak_next_7d=i % 2, page_id=str(i), qid="Q1", title="ignored")
            rows.append(row)
        return pd.DataFrame(rows)

    def test_threshold_features_use_each_articles_own_dates_and_thresholds(self):
        daily = pd.DataFrame([
            ("a", "2025-01-03", 920, 1000),
            ("b", "2025-01-03", 920, 2000),
            ("a", "2025-01-02", 80, 100),
            ("a", "2025-01-04", 9000, 1000),
            ("a", "2025-01-01", 1100, 2000),
            ("b", "2025-01-01", 0, 0),
        ], columns=["page_id", "date", "views", "threshold"])
        frame = pd.DataFrame({
            "page_id": ["b", "a", "a"],
            "date": ["2025-01-03", "2025-01-03", "2025-01-02"],
        }, index=[7, 4, 2])
        result = add_threshold_features(frame, daily)
        pd.testing.assert_index_equal(result.index, frame.index)
        np.testing.assert_allclose(result[THRESHOLD_FEATURES[0]], [0.46, 0.92, 0.80])
        np.testing.assert_allclose(result[THRESHOLD_FEATURES[1]], [np.nan, 0.37, np.nan])
        changed_future = daily.loc[daily["date"] != "2025-01-04"]
        pd.testing.assert_frame_equal(result, add_threshold_features(frame, changed_future))

    def test_threshold_matches_exhaustive_f1_and_highest_tie(self):
        y = np.array([0, 1, 1, 0, 1, 0, 1])
        probabilities = np.array([0.1, 0.2, 0.2, 0.4, 0.6, 0.8, 0.9])
        thresholds = np.unique(probabilities)
        scores = [f1_score(y, probabilities >= t) for t in thresholds]
        expected = max(t for t, score in zip(thresholds, scores) if np.isclose(score, max(scores)))
        self.assertEqual(best_threshold(y, probabilities), expected)
        self.assertAlmostEqual(metrics(y, probabilities, expected)["f1"], max(scores))
        self.assertEqual(best_threshold(np.array([1, 0, 0, 1]),
                                        np.array([0.1, 0.2, 0.3, 0.4])), 0.4)

    def test_only_declared_features_and_training_categories_are_used(self):
        train = self.frame()
        validation = train.copy()
        validation["topic"] = "unseen"
        model = build_pipeline("random_forest", {"n_estimators": 5, "max_depth": 2}, False, "global")
        model.fit(train, train["peak_next_7d"])
        encoder = model.named_steps["preprocessing"].named_transformers_["categorical"]
        self.assertNotIn("unseen", encoder.categories_[1])
        probabilities = model.predict_proba(validation)
        validation["peak_next_7d"] = 1 - validation["peak_next_7d"]
        validation["page_id"] = "changed"
        validation["forecast_day_of_week"] = 999
        validation["target_week_of_year"] = 999
        np.testing.assert_allclose(probabilities, model.predict_proba(validation), rtol=0, atol=1e-14)
        numeric, categorical = predictor_columns(False, "local")
        self.assertNotIn("domain", categorical)
        self.assertNotIn("target_week_of_year", numeric)

    def test_context_features_keep_unknown_separate_from_a_known_zero(self):
        train = self.frame()
        event, prior_peak = CONTEXT_FIELDS
        train[event] = np.nan
        train[prior_peak] = [np.nan, 0, 1] * 8
        validation = train.iloc[:3].copy()
        validation.loc[1, event] = 1

        model = build_pipeline("random_forest", {"n_estimators": 5}, False, "global",
                               context_features=CONTEXT_FIELDS)
        model.fit(train, train["peak_next_7d"])
        context = model.named_steps["preprocessing"].named_transformers_["context"]
        np.testing.assert_array_equal(context.transform(validation[CONTEXT_FIELDS]),
                                      [[-1, -1], [1, 0], [-1, 1]])
        self.assertEqual(model.predict_proba(validation).shape, (3, 2))
        integer_inputs = validation.loc[[1]].astype({field: int for field in CONTEXT_FIELDS})
        np.testing.assert_array_equal(context.transform(integer_inputs[CONTEXT_FIELDS]), [[1, 0]])
        self.assertEqual(model.predict_proba(integer_inputs).shape, (1, 2))

    def test_local_models_route_each_domain_and_reject_unknown_domains(self):
        train = self.frame()
        validation = train.iloc[::-1].reset_index(drop=True)
        models, probabilities = fit_candidate(train, validation, "random_forest",
                                              {"n_estimators": 5, "max_depth": 2}, True, "local")
        for i, row in validation.iterrows():
            expected = models[row["domain"]].predict_proba(validation.iloc[[i]])[0, 1]
            self.assertAlmostEqual(probabilities[i], expected, places=14)
        validation.loc[0, "domain"] = "new"
        with self.assertRaises(ValueError):
            fit_candidate(train, validation, "random_forest", {"n_estimators": 5}, False, "local")


if __name__ == "__main__":
    unittest.main()
