"""
Fetch article content using the same extraction logic as question_answer.py.
Saves results to data/articles.json.
"""

import json
import time
from pathlib import Path
import requests
from bs4 import BeautifulSoup

HERE = Path(__file__).parent

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/117.0.0.0 Safari/537.36"
}

ARTICLES = [
    {
        "id": "intl_001",
        "domain": "international_affairs",
        "title": "Trump and Xi's Meeting",
        "url": "https://www.bbc.com/news/live/cvgz8qverzqt",
    },
    {
        "id": "stock_001",
        "domain": "stock_market",
        "title": "Stock Futures Rise Ahead of Inflation Report",
        "url": "https://www.cnbc.com/2026/05/13/stock-market-today-live-updates.html",
    },
    {
        "id": "tech_001",
        "domain": "technology",
        "title": "Claude Mythos",
        "url": "https://www.bbc.com/news/articles/crk1py1jgzko",
    },
    {
        "id": "food_001",
        "domain": "food",
        "title": "World's Longest Tiramisu",
        "url": "https://www.bbc.com/news/articles/cgmem8n8xego",
    },
    {
        "id": "funny_001",
        "domain": "funny",
        "title": "Canadian Man Escaped Angry Turkeys by Jumping Into a Stranger's Car",
        "url": "https://www.upi.com/Odd_News/2026/02/25/canada-Ottawa-turkeys-chase-man/7251772035813/",
    },
    {
        "id": "tragic_001",
        "domain": "tragic",
        "title": "LaGuardia Airport Runway Collision in New York City",
        "url": "https://www.cbsnews.com/newyork/news/laguardia-airport-crash-ntsb-preliminary-report/",
    },
]


def fetch_article(url: str) -> tuple[str, str]:
    """Fetch and extract title + body text from a URL, same logic as Website class."""
    response = requests.get(url, headers=HTTP_HEADERS, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.string.strip() if soup.title else "No title found"

    if soup.body:
        for tag in soup.body(["script", "style", "img", "input"]):
            tag.decompose()
        body = soup.body.get_text(separator="\n", strip=True)
    else:
        body = ""

    return title, body


def main():
    results = []
    for article in ARTICLES:
        print(f"Fetching {article['id']}: {article['url']}")
        try:
            page_title, body = fetch_article(article["url"])
            entry = {**article, "page_title": page_title, "body": body}
            print(f"  OK — {len(body)} chars extracted")
        except Exception as e:
            entry = {**article, "page_title": "", "body": "", "error": str(e)}
            print(f"  FAILED — {e}")

        results.append(entry)
        time.sleep(1)

    output_path = HERE / "data" / "articles.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} articles to {output_path}")


if __name__ == "__main__":
    main()
