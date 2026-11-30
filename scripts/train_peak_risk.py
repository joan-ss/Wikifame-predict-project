"""Select peak-risk models by validation AUC-ROC and check them on late 2025."""

import hashlib
import json
from argparse import ArgumentParser
from datetime import date

import joblib
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

try:
    from .peak_risk_features import FEATURE_GROUPS, risk_feature_table
    from .train_peak_models import (
        CONTEXT_FIELDS, GRIDS, PERIODS, ROOT, best_threshold, build_pipeline, load_data,
        validation_metrics, write_csv,
    )
except ImportError:
    from peak_risk_features import FEATURE_GROUPS, risk_feature_table
    from train_peak_models import (
        CONTEXT_FIELDS, GRIDS, PERIODS, ROOT, best_threshold, build_pipeline, load_data,
        validation_metrics, write_csv,
    )


PROCESSED = ROOT / "data/processed"
DATASET = PROCESSED / "peak_prediction_dataset_2022_2025.csv"
MODEL_DIR = ROOT / "models/peak_risk"
REPORT_DIR = ROOT / "reports/peak_risk"
TRAIN_PERIOD = (date(2023, 1, 1), PERIODS["train"][1])
TRAIN_PATH = PROCESSED / "peak_train_context.csv"
VALIDATION_PATH = PROCESSED / "peak_validation_context.csv"
PREDICTION_COLUMNS = ["page_id", "date", "target_start", "target_end", "domain", "peak_next_7d"]
BASELINE = GRIDS["hist_gradient_boosting"][0]
REGULARIZED = {
    "max_iter": 240, "learning_rate": 0.05, "max_leaf_nodes": 7,
    "min_samples_leaf": 60, "l2_regularization": 5.0, "early_stopping": False,
}
COMBINED_PRESETS = {
    "smaller_trees": {**REGULARIZED, "max_leaf_nodes": 4, "max_iter": 320},
    "larger_leaves": {**REGULARIZED, "max_leaf_nodes": 12, "min_samples_leaf": 110},
    "weighted": {**REGULARIZED, "class_weight": "balanced"},
}


def enrich_frames(*frames):
    history = pd.read_csv(DATASET, usecols=["date", "page_id", "lag_1", "topic", "domain"],
                          dtype={"page_id": str}, parse_dates=["date"])
    latest = max(pd.to_datetime(frame["date"]).max() for frame in frames)
    features = risk_feature_table(history.loc[history["date"] <= latest])
    for frame in frames:
        keys = pd.MultiIndex.from_arrays([pd.to_datetime(frame["date"]), frame["page_id"]])
        yield frame.assign(**{name: column.to_numpy() for name, column in features.reindex(keys).items()})


def grouped_metrics(frame, scores, threshold):
    y = frame["peak_next_7d"].to_numpy()
    for domain in ["all", *sorted(frame["domain"].unique())]:
        mask = slice(None) if domain == "all" else frame["domain"].eq(domain).to_numpy()
        yield dict(domain=domain, **validation_metrics(y[mask], scores[mask], threshold))


def save_predictions(frame, runs, path):
    predictions = frame[PREDICTION_COLUMNS].copy()
    for name, scores in runs.items():
        predictions[f"{name}_score"] = scores
    write_csv(path, list(predictions.columns), predictions.to_dict("records"))


def input_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_and_select():
    train = load_data(TRAIN_PATH, *TRAIN_PERIOD, context_features=CONTEXT_FIELDS)
    validation = load_data(VALIDATION_PATH, *PERIODS["validation"], context_features=CONTEXT_FIELDS)
    train, validation = enrich_frames(train, validation)
    y = validation["peak_next_7d"].to_numpy()
    trials = []
    for group_names in ((), ("traffic",), ("recurrence",), ("related",),
                        ("traffic", "recurrence"), tuple(FEATURE_GROUPS)):
        features = [field for group in group_names for field in FEATURE_GROUPS[group]]
        stem = "_and_".join(group_names) or "context"
        for suffix, params in (("standard", BASELINE), ("regularized", REGULARIZED)):
            trials.append((f"{stem}_{suffix}", group_names, features, params))
        if group_names == ("traffic", "recurrence"):
            for suffix, params in COMBINED_PRESETS.items():
                trials.append((f"{stem}_{suffix}", group_names, features, params))
    rows, saved_scores = [], {}
    baseline, best = None, None
    with threadpool_limits(limits=2):
        for name, groups, features, params in trials:
            model = build_pipeline("hist_gradient_boosting", params, False, "global",
                                   extra_numeric_features=features, context_features=CONTEXT_FIELDS)
            model.fit(train, train["peak_next_7d"])
            scores = model.predict_proba(validation)[:, 1]
            threshold = best_threshold(y, scores)
            summary = list(grouped_metrics(validation, scores, threshold))
            overall = summary[0]
            rows.extend(dict(candidate=name, **row) for row in summary)
            run = dict(name=name, feature_groups=groups, predictors_added=features,
                       params=params, validation=overall)
            print(f"{name}: AUC-ROC={overall['roc_auc']:.4f}, AP={overall['average_precision']:.4f}",
                  flush=True)
            bundle = (run, model, scores)
            if name == "context_standard":
                baseline = bundle
            if best is None or overall["roc_auc"] > best[0]["validation"]["roc_auc"]:
                best = bundle

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = dict(selection_metric="roc_auc", threshold_metric="validation_f1",
                    train_rows=len(train), validation_rows=len(validation),
                    sklearn_version=sklearn.__version__,
                    inputs={p.name: input_hash(p) for p in (DATASET, TRAIN_PATH, VALIDATION_PATH)})
    for role, (run, model, scores) in (("baseline", baseline), ("selected", best)):
        joblib.dump(model, MODEL_DIR / f"{role}.joblib", compress=3)
        manifest[role] = run
        saved_scores[role] = scores
    (MODEL_DIR / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(REPORT_DIR / "validation.csv", list(rows[0]), rows)
    save_predictions(validation, saved_scores, REPORT_DIR / "validation_predictions.csv")


def load_late_2025():
    test = pd.read_csv(DATASET, dtype={"page_id": str, "qid": str})
    start, end = (day.isoformat() for day in PERIODS["test"])
    test = test.loc[test["target_start"].ge(start) & test["target_end"].le(end)].copy()
    test = test.sort_values(["date", "page_id"])
    original = load_data(PROCESSED / "peak_test.csv", *PERIODS["test"])
    original = original.sort_values(["date", "page_id"])
    pd.testing.assert_frame_equal(
        test[PREDICTION_COLUMNS].reset_index(drop=True),
        original[PREDICTION_COLUMNS].reset_index(drop=True),
        check_dtype=False, check_exact=True,
    )
    (test,) = enrich_frames(test)
    return test


def evaluate_late_2025():
    manifest = json.loads((MODEL_DIR / "selection.json").read_text(encoding="utf-8"))
    for name, digest in manifest["inputs"].items():
        if input_hash(PROCESSED / name) != digest:
            raise ValueError(f"Model selection input has changed: {name}")
    test = load_late_2025()
    rows, saved_scores = [], {}
    with threadpool_limits(limits=2):
        for role in ("baseline", "selected"):
            model = joblib.load(MODEL_DIR / f"{role}.joblib")
            run = manifest[role]
            scores = model.predict_proba(test)[:, 1]
            threshold = run["validation"]["threshold"]
            saved_scores[role] = scores
            rows.extend(dict(role=role, candidate=run["name"], **row)
                        for row in grouped_metrics(test, scores, threshold))
    write_csv(REPORT_DIR / "late_2025.csv", list(rows[0]), rows)
    save_predictions(test, saved_scores, REPORT_DIR / "late_2025_predictions.csv")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-late-2025", action="store_true",
                        help="Score the saved models with the validation thresholds.")
    if parser.parse_args().evaluate_late_2025:
        evaluate_late_2025()
    else:
        train_and_select()
