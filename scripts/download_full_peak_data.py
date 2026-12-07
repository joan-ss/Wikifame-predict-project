"""Extend the pilot to 150 articles with daily English Wikipedia pageviews."""

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .build_peak_reference import read_pageviews
from .download_pageviews_2022 import API
from .split_peak_dataset import ROOT, read_csv, write_csv

RAW = ROOT / "data/raw"
FULL = RAW / "full"
CACHE = ROOT / "logs/full_pageviews"
START, END = date(2022, 1, 1), date(2025, 12, 31)
DATES = {START + timedelta(days=i) for i in range((END - START).days + 1)}
QUOTAS = dict.fromkeys(("deporte", "ciencia_tecnologia", "cine_television", "musica", "politica"), 30)
ARTICLE_FIELDS = ["page_id", "qid", "title", "domain", "topic", "topic_type"]
VIEW_FIELDS = ["page_id", "date", "views"]
USER_AGENT = "WikiFameResearch/1.0 (https://github.com/joan-ss/Wikifame-predict-project)"
SEED = 42


class IneligibleArticle(ValueError):
    """The candidate cannot provide a comparable observation series."""


def fetch_json(url):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=30) as response:
                data = json.load(response)
            if "error" in data:
                raise RuntimeError(f"Wikimedia API error: {data['error']}")
            return data
        except HTTPError as error:
            if attempt == 4 or (error.code != 429 and error.code < 500):
                raise
            retry_after = error.headers.get("Retry-After", "")
            sleep(int(retry_after) if retry_after.isdigit() else 2 ** attempt)
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
            sleep(2 ** attempt)


def resolve(candidate):
    params = urlencode(dict(action="query", titles=candidate["title"], redirects=1,
                            prop="pageprops|revisions", ppprop="wikibase_item|disambiguation",
                            rvdir="newer", rvlimit=1, rvprop="timestamp",
                            format="json", formatversion=2))
    page, = fetch_json(f"https://en.wikipedia.org/w/api.php?{params}")["query"]["pages"]
    props = page.get("pageprops", {})
    if page.get("ns") != 0 or "wikibase_item" not in props or "disambiguation" in props:
        raise IneligibleArticle("missing article, Wikidata item or unambiguous mainspace title")
    first_revision = date.fromisoformat(page["revisions"][0]["timestamp"][:10])
    if first_revision >= START:
        raise IneligibleArticle(f"first revision on {first_revision}")
    return dict(page_id=str(page["pageid"]), qid=props["wikibase_item"], title=page["title"],
                **{field: candidate[field] for field in ("domain", "topic", "topic_type")})


def download_views(article, *, title=None, start=START, end=END):
    page_id = article["page_id"]
    title = title or article["title"]
    encoded_title = quote(title.replace(" ", "_"), safe="")
    cached = CACHE / f"{page_id}_{start}_{end}_{encoded_title}.csv"
    expected_dates = {start + timedelta(days=i) for i in range((end - start).days + 1)}
    if cached.exists():
        counts = read_pageviews(cached)[page_id]
    else:
        url = f"{API}/en.wikipedia.org/all-access/user/{encoded_title}/daily/{start:%Y%m%d}00/{end:%Y%m%d}00"
        try:
            items = fetch_json(url)["items"]
        except HTTPError as error:
            if error.code == 404:
                raise IneligibleArticle(f"no pageviews under {title}") from error
            raise
        counts = {}
        for item in items:
            day = date.fromisoformat(item["timestamp"][:8])
            views = item["views"]
            if day in counts or type(views) is not int or views < 0:
                raise ValueError(f"Invalid pageviews for {title} on {day}")
            counts[day] = views
    if counts.keys() != expected_dates:
        raise IneligibleArticle(f"{len(expected_dates - counts.keys())} missing daily observations under {title}")
    if not cached.exists():
        write_csv(cached, VIEW_FIELDS, view_rows({page_id: counts}))
    return counts


def view_rows(series):
    for page_id, daily in series.items():
        for day in sorted(daily):
            yield dict(page_id=page_id, date=day, views=daily[day])


def select_stratum(candidates, pilot_ids):
    counts = {int(row["quota"]) for row in candidates}
    quota, = counts
    selected, audit = [], []
    seen = set(pilot_ids)
    for candidate in candidates:
        entry = {**candidate, "canonical_title": "", "status": "", "reason": ""}
        try:
            article = resolve(candidate)
            entry["canonical_title"] = article["title"]
            if article["page_id"] in seen:
                raise IneligibleArticle("duplicate article")
            seen.add(article["page_id"])
            selected.append((article, download_views(article)))
        except IneligibleArticle as error:
            entry.update(status="excluded", reason=str(error))
        else:
            entry["status"] = "selected"
        audit.append(entry)
        if len(selected) == quota:
            print(f"{candidate['domain']} / {candidate['topic']}: {quota} added", flush=True)
            return selected, audit
    raise ValueError(f"Insufficient eligible articles in {candidates[0]['topic']}: {audit}")


def main():
    pilot = read_csv(RAW / "articles.csv")
    series = read_pageviews(RAW / "pageviews_2022.csv")
    for page_id, daily in read_pageviews(RAW / "pageviews.csv").items():
        if series[page_id].keys() & daily.keys():
            raise ValueError(f"Overlapping pilot dates: {page_id}")
        series[page_id].update(daily)
    pilot_ids = {row["page_id"] for row in pilot}
    strata = defaultdict(list)
    for candidate in read_csv(FULL / "candidates.csv"):
        strata[candidate["domain"], candidate["topic"]].append(candidate)
    rng = random.Random(SEED)
    for candidates in strata.values():
        rng.shuffle(candidates)
    additions, all_audit = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(select_stratum, candidates, pilot_ids) for candidates in strata.values()]
        for job in jobs:
            selected, audit = job.result()
            additions.extend(selected)
            all_audit.extend(audit)
    articles = pilot + [article for article, _ in additions]
    series.update((article["page_id"], daily) for article, daily in additions)
    by_id = {article["page_id"]: article for article in articles}
    for row in read_csv(FULL / "title_history.csv"):
        page_id = row["page_id"]
        if page_id in by_id:
            series[page_id].update(download_views(by_id[page_id], title=row["historical_title"],
                                   start=date.fromisoformat(row["start_date"]),
                                   end=date.fromisoformat(row["end_date"])))
    if Counter(row["domain"] for row in articles) != QUOTAS or any(
        len({row[field] for row in articles}) != 150 for field in ("page_id", "qid")
    ):
        raise ValueError("Invalid sample quotas or duplicate article identifiers")
    if series.keys() != {row["page_id"] for row in articles} or any(
        daily.keys() != DATES for daily in series.values()
    ):
        raise ValueError("The complete set must contain all dates for all 150 articles")
    write_csv(FULL / "sampling_audit.csv", list(all_audit[0]), all_audit)
    write_csv(FULL / "articles.csv", ARTICLE_FIELDS, articles)
    write_csv(FULL / "pageviews.csv", VIEW_FIELDS, view_rows(series))
    print(f"{len(articles)} articles, {sum(map(len, series.values())):,} daily observations", flush=True)


if __name__ == "__main__":
    main()
