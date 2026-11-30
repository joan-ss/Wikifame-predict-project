"""Build the 2022–2025 dataset with announced events and prior-year peaks."""

from collections import defaultdict
from datetime import date, timedelta

try:
    from .build_peak_episodes import classify_days
    from .build_peak_labels import FIELDS as LABEL_FIELDS, HORIZON_DAYS, label_rows
    from .build_peak_prediction_dataset import FIELDS, ROOT, dataset_rows, read_articles
    from .build_peak_reference import read_pageviews, reference_rows
    from .split_peak_dataset import read_csv, write_csv
except ImportError:
    from build_peak_episodes import classify_days
    from build_peak_labels import FIELDS as LABEL_FIELDS, HORIZON_DAYS, label_rows
    from build_peak_prediction_dataset import FIELDS, ROOT, dataset_rows, read_articles
    from build_peak_reference import read_pageviews, reference_rows
    from split_peak_dataset import read_csv, write_csv


CONTEXT_FIELDS = ["scheduled_event_next_7d", "peak_same_week_previous_year"]
PRIOR_YEAR_OFFSET = timedelta(weeks=52)


def announced_event_days(events, articles):
    """Return article and issue-date pairs with an already announced event in the horizon."""
    alert_days = defaultdict(set)
    for event in events:
        page_id = event["page_id"]
        if page_id not in articles:
            raise ValueError(f"Unknown article in scheduled events: {page_id}")
        if event["status"] != "verificado":
            continue
        scheduled = date.fromisoformat(event["scheduled_date"])
        announced = date.fromisoformat(event["announcement_date"])
        if announced >= scheduled:
            raise ValueError(f"Event was not announced in advance: {event['event']}")
        first = max(announced, scheduled - timedelta(days=HORIZON_DAYS))
        alert_days[page_id].update(first + timedelta(days=i)
                                   for i in range((scheduled - first).days))
    return alert_days


def daily_states_from_pageviews(series):
    reference = (
        dict(page_id=page_id, date=str(day), views=views,
             median_30="" if median is None else str(median),
             iqr_30="" if iqr is None else str(iqr))
        for page_id, day, views, median, iqr in reference_rows(series)
    )
    yield from classify_days(reference)


def labels_from_pageviews(series):
    days = (dict(page_id=page_id, date=str(day), peak_start="" if start is None else str(start))
            for page_id, day, _, _, _, start in daily_states_from_pageviews(series))
    for row in label_rows(days):
        yield dict(zip(LABEL_FIELDS, ("" if value is None else str(value) for value in row)))


def add_context(rows, labels, events):
    previous_labels = {(row["page_id"], row["date"]): row["peak_next_7d"] for row in labels}
    for row in rows:
        page_id = row["page_id"]
        day = date.fromisoformat(row["date"])
        previous_date = str(day - PRIOR_YEAR_OFFSET)
        yield {**row,
               "scheduled_event_next_7d": 1 if day in events.get(page_id, ()) else None,
               "peak_same_week_previous_year": previous_labels.get((page_id, previous_date), "")}


def load_history(raw, articles):
    history = read_pageviews(raw / "pageviews_2022.csv")
    recent = read_pageviews(raw / "pageviews.csv")
    if history.keys() != articles.keys() or recent.keys() != articles.keys():
        raise ValueError("Pageviews must cover the same articles as the pilot metadata")
    for page_id, daily in history.items():
        if daily.keys() & recent[page_id].keys():
            raise ValueError(f"Overlapping pageview dates for {page_id}")
        daily.update(recent[page_id])
    return history


def main():
    raw = ROOT / "data/raw"
    articles = read_articles(raw / "articles.csv")
    history = load_history(raw, articles)
    labels = list(labels_from_pageviews(history))
    events = announced_event_days(read_csv(ROOT / "reports/peak_scheduled_events.csv"), articles)
    rows = dataset_rows(labels, history, articles)
    output = ROOT / "data/processed/peak_prediction_dataset_2022_2025.csv"
    write_csv(output, FIELDS + CONTEXT_FIELDS, add_context(rows, labels, events))
    print(f"Wrote {len(labels)} prediction rows for {len(articles)} articles to {output}.")


if __name__ == "__main__":
    main()
