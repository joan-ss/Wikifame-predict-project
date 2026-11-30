"""Download daily 2022 English Wikipedia pageviews for the pilot articles."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

try:
    from .split_peak_dataset import ROOT, read_csv, write_csv
except ImportError:
    from split_peak_dataset import ROOT, read_csv, write_csv


START = date(2022, 1, 1)
END = date(2022, 12, 31)
EXPECTED_DATES = {START + timedelta(days=i) for i in range((END - START).days + 1)}
API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
USER_AGENT = "WikiFameResearchPilot/1.0 (academic pilot using public Wikimedia analytics)"


def download_article(article):
    title = quote(article["title"].replace(" ", "_"), safe="")
    url = f"{API}/en.wikipedia.org/all-access/user/{title}/daily/{START:%Y%m%d}00/{END:%Y%m%d}00"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                items = json.load(response)["items"]
            break
        except HTTPError as error:
            if attempt == 2 or (error.code != 429 and error.code < 500):
                raise RuntimeError(f"Could not download {article['title']}: HTTP {error.code}") from error
            retry_after = error.headers.get("Retry-After", "")
            sleep(int(retry_after) if retry_after.isdigit() else 2 ** attempt)
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download {article['title']}: {error}") from error
            sleep(2 ** attempt)

    counts = {}
    for item in items:
        stamp = item["timestamp"]
        day = date.fromisoformat(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}")
        views = item["views"]
        if day in counts or type(views) is not int or views < 0:
            raise ValueError(f"Invalid pageviews for {article['title']} on {day}")
        counts[day] = views
    if set(counts) != EXPECTED_DATES:
        raise ValueError(f"Incomplete or out-of-range dates for {article['title']}")
    return [dict(page_id=article["page_id"], date=day, views=counts[day]) for day in sorted(counts)]


def main():
    raw = ROOT / "data/raw"
    articles = read_csv(raw / "articles.csv")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for result in pool.map(download_article, articles) for row in result]
    output = raw / "pageviews_2022.csv"
    write_csv(output, ["page_id", "date", "views"], rows)
    print(f"Wrote {len(rows)} pageviews for {len(articles)} articles to {output}.")


if __name__ == "__main__":
    main()
