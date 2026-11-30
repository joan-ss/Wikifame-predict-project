"""Compare Random Forest with and without threshold features in validation."""

import json

import pandas as pd
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

try:
    from .train_peak_models import ROOT, best_threshold, build_pipeline, load_data, validation_metrics
except ImportError:
    from train_peak_models import ROOT, best_threshold, build_pipeline, load_data, validation_metrics


THRESHOLD_FEATURES = ("views_to_threshold", "views_to_threshold_change_2d")


def add_threshold_features(frame, daily):
    """Use each day's own peak threshold and exact calendar offsets."""
    observations = daily.assign(date=pd.to_datetime(daily["date"])).set_index(["page_id", "date"])
    if not observations.index.is_unique:
        raise ValueError("Duplicate article and date in daily peak data")
    thresholds = observations["threshold"]
    ratios = observations["views"] / thresholds.where(thresholds > 0)
    dates = pd.to_datetime(frame["date"])
    current = ratios.reindex(pd.MultiIndex.from_arrays([frame["page_id"], dates])).to_numpy()
    earlier = ratios.reindex(pd.MultiIndex.from_arrays([
        frame["page_id"], dates - pd.Timedelta(days=2),
    ])).to_numpy()
    return frame.assign(views_to_threshold=current, views_to_threshold_change_2d=current - earlier)


def recall_at_minimum_precision(y, scores, minimum_precision):
    precision, recall, _ = precision_recall_curve(y, scores)
    # The final point on the curve represents no alerts and has no threshold.
    eligible = recall[:-1][precision[:-1] >= minimum_precision]
    return float(eligible.max()) if eligible.size else 0.0


def main():
    processed = ROOT / "data/processed"
    train = load_data(processed / "peak_train.csv", "2024-01-01", "2024-12-31")
    validation = load_data(processed / "peak_validation.csv", "2025-01-01", "2025-06-30")
    daily = pd.read_csv(processed / "peak_days.csv", dtype={"page_id": str},
                        usecols=["page_id", "date", "views", "threshold"])
    daily = daily.loc[daily["date"] <= validation["date"].max()]
    train = add_threshold_features(train, daily)
    validation = add_threshold_features(validation, daily)
    for name, frame in (("train", train), ("validation", validation)):
        if frame[list(THRESHOLD_FEATURES)].isna().any().any():
            raise ValueError(f"Missing threshold features in {name}; comparison requires identical rows")

    manifest = json.loads((ROOT / "models/peak/selection.json").read_text(encoding="utf-8"))
    config = manifest["selected"]["random_forest_global"]
    y = validation["peak_next_7d"].to_numpy()
    outcomes = []
    with threadpool_limits(limits=2):
        for name, features in (("original", ()), ("with_threshold_features", THRESHOLD_FEATURES)):
            model = build_pipeline(config["algorithm"], config["params"], config["calendar"],
                                   config["strategy"], extra_numeric_features=features)
            model.fit(train, train["peak_next_7d"])
            scores = model.predict_proba(validation)[:, 1]
            threshold = best_threshold(y, scores)
            outcomes.append((name, scores, validation_metrics(y, scores, threshold)))

    minimum_precision = outcomes[0][2]["precision"]
    summary = []
    domains = ["all", *sorted(validation["domain"].unique())]
    for name, scores, overall in outcomes:
        for domain in domains:
            mask = slice(None) if domain == "all" else validation["domain"].eq(domain).to_numpy()
            row = validation_metrics(y[mask], scores[mask], overall["threshold"])
            summary.append(dict(variant=name, domain=domain, **row))
    print(pd.DataFrame(summary)[["variant", "domain", "average_precision", "roc_auc", "threshold",
                                 "precision", "recall", "f1", "alerts"]].to_string(index=False))
    print(f"Maximum recall at precision >= {minimum_precision:.4f}")
    for name, scores, _ in outcomes:
        print(f"{name}: {recall_at_minimum_precision(y, scores, minimum_precision):.4f}")


if __name__ == "__main__":
    main()
