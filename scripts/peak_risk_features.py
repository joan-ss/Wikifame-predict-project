"""Historical features for ranking the risk of a peak in the next seven days."""

import numpy as np
import pandas as pd


FEATURE_GROUPS = {
    "traffic": (
        "views_to_peak_threshold", "threshold_ratio_change_2d", "max_threshold_ratio_7d",
        "high_days_7d", "weekday_traffic_ratio", "recent_baseline_ratio",
    ),
    "recurrence": (
        "days_since_peak", "peak_start_rate_30d", "peak_start_rate_90d",
        "peak_start_rate_365d", "prior_year_target_peak_count", "prior_year_nearby_peak_count",
        "prior_year_target_max_threshold_ratio", "prior_year_nearby_max_threshold_ratio",
    ),
    "related": ("topic_peer_max_ratio", "topic_peer_mean_ratio", "domain_peer_mean_ratio"),
}


def daily_risk_features(views):
    """Use a daily date index and one column per article."""
    past = views.shift(1).rolling(30)
    median = past.median()
    iqr = past.quantile(0.75) - past.quantile(0.25)
    threshold = median + 3 * iqr
    threshold = threshold.where(threshold >= 2 * median, 2 * median)
    ratio = views.div(threshold.where(threshold > 0))

    high = views.gt(threshold).astype(float).where(views.notna() & threshold.notna())
    previous_high = high.shift(1)
    starts = (high.eq(1) & previous_high.eq(0)).astype(float)
    starts = starts.where(high.eq(0) | (high.notna() & previous_high.notna()))
    elapsed_days = pd.DataFrame(
        np.broadcast_to(np.arange(len(views))[:, None], views.shape),
        index=views.index, columns=views.columns,
    )
    age = elapsed_days - elapsed_days.where(starts.eq(1)).ffill()

    # Match the weekday of issue day t, using only preceding weeks.
    weekday_mean = sum(views.shift(lag) for lag in (7, 14, 21, 28)) / 4
    return {
        "views_to_peak_threshold": ratio,
        "threshold_ratio_change_2d": ratio - ratio.shift(2),
        "max_threshold_ratio_7d": ratio.rolling(7).max(),
        "high_days_7d": high.rolling(7).sum(),
        "weekday_traffic_ratio": (1 + views).div(1 + weekday_mean),
        "recent_baseline_ratio": (1 + views.rolling(7).median()).div(1 + median),
        "days_since_peak": age,
        "peak_start_rate_30d": starts.rolling(30).mean(),
        "peak_start_rate_90d": starts.rolling(90).mean(),
        "peak_start_rate_365d": starts.rolling(365, min_periods=90).mean(),
        # At t, the seven equivalent target days ended at t - 364 + 7.
        "prior_year_target_peak_count": starts.rolling(7).sum().shift(357),
        "prior_year_nearby_peak_count": starts.rolling(21).sum().shift(350),
        "prior_year_target_max_threshold_ratio": ratio.rolling(7).max().shift(357),
        "prior_year_nearby_max_threshold_ratio": ratio.rolling(21).max().shift(350),
    }


def peer_features(ratio, articles):
    """Summarize other articles on the same date and scale."""
    by_article = articles.set_index("page_id")
    topic_mean = pd.DataFrame(index=ratio.index, columns=ratio.columns, dtype=float)
    topic_max = topic_mean.copy()
    domain_mean = topic_mean.copy()
    for page_id in ratio:
        row = by_article.loc[page_id]
        peers = by_article.index.difference([page_id])
        same_domain = peers[by_article.loc[peers, "domain"].eq(row["domain"])]
        same_topic = same_domain[by_article.loc[same_domain, "topic"].eq(row["topic"])]
        topic_mean[page_id] = ratio[same_topic].mean(axis=1)
        topic_max[page_id] = ratio[same_topic].max(axis=1)
        domain_mean[page_id] = ratio[same_domain].mean(axis=1)
    return {
        "topic_peer_mean_ratio": topic_mean,
        "topic_peer_max_ratio": topic_max,
        "domain_peer_mean_ratio": domain_mean,
    }


def risk_feature_table(dataset):
    views = dataset.pivot(index="date", columns="page_id", values="lag_1").sort_index()
    views = views.asfreq("D")
    features = daily_risk_features(views)
    articles = dataset[["page_id", "domain", "topic"]].drop_duplicates()
    features.update(peer_features(features["views_to_peak_threshold"], articles))
    keys = pd.MultiIndex.from_product([views.index, views.columns], names=["date", "page_id"])
    return pd.DataFrame({name: wide.to_numpy().ravel() for name, wide in features.items()}, index=keys)
