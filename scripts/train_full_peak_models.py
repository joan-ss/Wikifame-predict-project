"""Prepare, train and evaluate the 150-article peak prediction experiment."""

import hashlib
import json
import platform
from argparse import ArgumentParser
from collections import Counter
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .build_peak_context_dataset import add_context, daily_states_from_pageviews, labels_from_pageviews
from .build_peak_episodes import EPISODE_FIELDS, collect_episodes
from .build_peak_prediction_dataset import FIELDS, dataset_rows, read_articles
from .build_peak_reference import read_pageviews
from .download_full_peak_data import DATES, FULL, QUOTAS, RAW
from .evaluate_peak_baselines import score_frame, training_frequencies
from .evaluate_peak_test import episode_results, episode_summary
from .peak_risk_features import FEATURE_GROUPS, risk_feature_table
from .split_peak_dataset import PERIODS, ROOT, read_csv, split_rows, write_csv
from .train_peak_models import (
    GRIDS, SEED, best_threshold, fit_candidate, load_data, predictor_columns, validation_metrics,
)
from .train_peak_risk import COMBINED_PRESETS, PREDICTION_COLUMNS


PROCESSED = ROOT / "data/processed/full"
MODELS = ROOT / "models/peak_full"
REPORT = ROOT / "reports/peak_full"
SPLITS = {**PERIODS, "train": (date(2023, 1, 1), PERIODS["train"][1])}
DATASET = PROCESSED / "peak_prediction_dataset.csv"
CONTEXT = ["peak_same_week_previous_year"]
RISK = FEATURE_GROUPS["traffic"] + FEATURE_GROUPS["recurrence"]
REDUCTIONS = {
    "risk_full": (),
    "risk_reduced": ("trend_30", "lag_1", "lag_5", "lag_4", "lag_7", "lag_6", "lag_3", "high_days_7d"),
}
COMPACT = {
    "peak_intensity_7", "views_to_peak_threshold", "weekday_traffic_ratio",
    "recent_baseline_ratio", "peak_start_rate_365d", "prior_year_target_max_threshold_ratio",
    "topic_type",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare():
    articles = read_articles(FULL / "articles.csv")
    series = read_pageviews(FULL / "pageviews.csv")
    if Counter(row["domain"] for row in articles.values()) != QUOTAS or series.keys() != articles.keys():
        raise ValueError("Expected 30 articles with pageviews in each of the five domains")
    if any(daily.keys() != DATES for daily in series.values()):
        raise ValueError("Expected complete daily observations for every article")
    labels = list(labels_from_pageviews(series))
    rows = dataset_rows(labels, series, articles)
    # Event coverage is only available for the pilot, so use traffic history and metadata uniformly.
    rows = ({field: row[field] for field in FIELDS + CONTEXT} for row in add_context(rows, labels, {}))
    write_csv(DATASET, FIELDS + CONTEXT, rows)
    episodes = (dict(zip(EPISODE_FIELDS, episode))
                for episode in collect_episodes(daily_states_from_pageviews(series)))
    write_csv(PROCESSED / "peak_episodes.csv", EPISODE_FIELDS, episodes)
    splits, excluded = split_rows(read_csv(DATASET), periods=SPLITS)
    counts = dict(excluded=dict(Counter(row["exclusion_reason"] for row in excluded)), splits={})
    for name, rows in splits.items():
        write_csv(PROCESSED / f"peak_{name}.csv", FIELDS + CONTEXT, rows)
        start, end = SPLITS[name]
        period_days = (end - start).days + 1
        expected = (period_days - 6) * len(articles)
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} complete rows, got {len(rows)}")
        counts["splits"][name] = dict(rows=len(rows), positives=sum(row["peak_next_7d"] == "1" for row in rows))
    save_json(REPORT / "data_summary.json", counts)
    print(counts, flush=True)


def load_split(name):
    return load_data(PROCESSED / f"peak_{name}.csv", *SPLITS[name], context_features=CONTEXT)


def enrich(*frames):
    history = pd.read_csv(DATASET, usecols=["date", "page_id", "lag_1", "topic", "domain"],
                          dtype={"page_id": str}, parse_dates=["date"])
    cutoff = max(frame.date.max() for frame in frames)
    features = risk_feature_table(history.loc[history.date <= pd.Timestamp(cutoff)])
    for frame in frames:
        keys = pd.MultiIndex.from_arrays([pd.to_datetime(frame.date), frame.page_id])
        yield frame.assign(**{name: features[name].reindex(keys).to_numpy() for name in RISK})


def candidates(algorithm):
    for calendar in (False, True):
        for index, params in enumerate(GRIDS[algorithm], 1):
            yield dict(name=f"standard_calendar{int(calendar)}_{index}", params=params, calendar=calendar,
                       context_features=[], extra_numeric_features=[], excluded_features=[])
    if algorithm == "hist_gradient_boosting":
        columns = [field for group in predictor_columns(False, "global") for field in group]
        compact_removals = sorted(set(columns + CONTEXT + list(RISK)) - COMPACT)
        for name, removed in {**REDUCTIONS, "risk_compact": compact_removals}.items():
            yield dict(name=name, params=COMBINED_PRESETS["smaller_trees"], calendar=False,
                       context_features=CONTEXT, extra_numeric_features=list(RISK), excluded_features=list(removed))


def masks(frame):
    yield "all", np.ones(len(frame), dtype=bool)
    for domain in sorted(frame.domain.unique()):
        yield domain, frame.domain.eq(domain).to_numpy()


def write_table(directory, name, rows):
    write_csv(directory / f"{name}.csv", list(rows[0]), rows)


def selection_inputs():
    return [FULL / "articles.csv", FULL / "pageviews.csv", DATASET,
            PROCESSED / "peak_train.csv", PROCESSED / "peak_validation.csv"]


def train():
    training, validation = enrich(load_split("train"), load_split("validation"))
    y = validation.peak_next_7d.to_numpy()
    predictions = validation[PREDICTION_COLUMNS].copy()
    summaries, selected = [], {}
    MODELS.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        for algorithm in GRIDS:
            for strategy in ("global", "local"):
                key = f"{algorithm}_{strategy}"
                best = None
                for candidate in candidates(algorithm):
                    options = {name: value for name, value in candidate.items() if name != "name"}
                    models, scores = fit_candidate(training, validation, algorithm=algorithm,
                                                   strategy=strategy, **options)
                    threshold = best_threshold(y, scores)
                    results = [(domain, validation_metrics(y[mask], scores[mask], threshold))
                               for domain, mask in masks(validation)]
                    overall = results[0][1]
                    summaries.extend(dict(model=key, candidate=candidate["name"], domain=domain, **metrics)
                                     for domain, metrics in results)
                    print(f"{key} / {candidate['name']}: AP={overall['average_precision']:.4f}", flush=True)
                    if best is None or overall["average_precision"] > best[0]["metrics"]["average_precision"]:
                        best = (dict(algorithm=algorithm, strategy=strategy, **candidate, metrics=overall),
                                models, scores)
                config, models, scores = best
                path = MODELS / f"{key}.joblib"
                joblib.dump(models, path, compress=3)
                preprocessor = next(iter(models.values())).named_steps["preprocessing"]
                predictors = [field for _, _, fields in preprocessor.transformers for field in fields]
                selected[key] = dict(config, predictors=predictors, sha256=digest(path))
                predictions[f"{key}_probability"] = scores
                predictions[f"{key}_alert"] = (scores >= config["metrics"]["threshold"]).astype(int)
    winners = {strategy: max((k for k in selected if selected[k]["strategy"] == strategy),
                              key=lambda k: selected[k]["metrics"]["average_precision"])
               for strategy in ("global", "local")}
    default_model = max(winners.values(), key=lambda key: selected[key]["metrics"]["average_precision"])
    scores = score_frame(validation, training_frequencies(training), read_pageviews(FULL / "pageviews.csv"))
    thresholds = {name: best_threshold(y, values) for name, values in scores.items()}
    for name, values in scores.items():
        predictions[f"{name}_score"] = values
        predictions[f"{name}_alert"] = (values >= thresholds[name]).astype(int)
        summaries.extend(dict(model=name, candidate="baseline", domain=domain,
                              **validation_metrics(y[mask], values[mask], thresholds[name]))
                         for domain, mask in masks(validation))
    save_json(MODELS / "selection.json", dict(
        seed=SEED, selection_metric="average_precision", threshold_metric="validation_f1",
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, joblib=joblib.__version__),
        inputs={str(path.relative_to(ROOT)): digest(path) for path in selection_inputs()},
        local_selection="pooled validation AP and shared hyperparameters and threshold",
        baseline_thresholds=thresholds, selected=selected, winners=winners, default_model=default_model,
    ))
    write_table(REPORT, "validation_candidates", summaries)
    predictions.to_csv(REPORT / "validation_predictions.csv", index=False)
    print(f"Selected in validation: {winners}. Primary model: {default_model}", flush=True)


def test_model(key, config, frame):
    path = MODELS / f"{key}.joblib"
    if digest(path) != config["sha256"]:
        raise ValueError(f"Model differs from selection: {key}")
    scores = np.full(len(frame), np.nan)
    for domain, model in joblib.load(path).items():
        mask = np.ones(len(frame), dtype=bool) if domain == "all" else frame.domain.eq(domain).to_numpy()
        scores[mask] = model.predict_proba(frame.loc[mask])[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError(f"Incomplete predictions: {key}")
    return scores


def evaluate():
    selection_path = MODELS / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    for name, checksum in selection["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input differs from selection: {name}")
    (test,) = enrich(load_split("test"))
    episodes_path = PROCESSED / "peak_episodes.csv"
    episodes = pd.read_csv(episodes_path, dtype={"page_id": str})
    pilot = test.page_id.isin(read_articles(RAW / "articles.csv")).to_numpy()
    predictions = test[PREDICTION_COLUMNS].copy()
    predictions["cohort"] = np.where(pilot, "pilot", "new")
    baseline_scores = score_frame(test, training_frequencies(load_split("train")),
                                  read_pageviews(FULL / "pageviews.csv"))
    with threadpool_limits(limits=2):
        runs = [(key, test_model(key, config, test), config["metrics"]["threshold"])
                for key, config in selection["selected"].items()]
    runs.extend((name, values, selection["baseline_thresholds"][name])
                for name, values in baseline_scores.items())
    summaries, episode_details = [], []
    for name, scores, threshold in runs:
        alerts = scores >= threshold
        predictions[f"{name}_score"] = scores
        predictions[f"{name}_alert"] = alerts.astype(int)
        records = episode_results(test, episodes, alerts)
        episode_details.extend(dict(model=name, **record) for record in records)
        for group, mask in [*masks(test), ("pilot", pilot), ("new", ~pilot)]:
            subset = test.loc[mask]
            ids = set(subset.page_id)
            metrics = validation_metrics(subset.peak_next_7d.to_numpy(), scores[mask], threshold)
            coverage = episode_summary([record for record in records if record["page_id"] in ids])
            summaries.append(dict(model=name, group=group, articles=len(ids), **metrics, **coverage,
                                  alerts_per_week=int(alerts[mask].sum()) / (subset.date.nunique() / 7)))
        overall = next(row for row in summaries if row["model"] == name and row["group"] == "all")
        print(f"{name}: test AP={overall['average_precision']:.4f}, F1={overall['f1']:.4f}", flush=True)
    predictions.to_csv(REPORT / "test_predictions.csv", index=False)
    write_table(REPORT, "test_summary", summaries)
    write_table(REPORT, "test_episodes", episode_details)
    save_json(REPORT / "test_audit.json", dict(selection_sha256=digest(selection_path),
              test_sha256=digest(PROCESSED / "peak_test.csv"), episodes_sha256=digest(episodes_path),
              refit=False, thresholds_retuned=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "train", "evaluate"), default="all")
    stage = parser.parse_args().stage
    for name, function in (("prepare", prepare), ("train", train), ("evaluate", evaluate)):
        if stage in ("all", name):
            function()
