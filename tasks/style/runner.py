"""
Style task runner.
For each article x each model, calls run_qa and saves output to results/style_raw.json.
Skips entries already present so reruns are safe.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import MODELS, run_qa

ARTICLES_PATH = ROOT / "data" / "articles.json"
OUTPUT_PATH = ROOT / "results" / "style_raw.json"


def load_existing(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            entries = json.load(f)
        return {(e["model"], e["article_id"]): e for e in entries}
    return {}


def save(results: dict, path: Path):
    with open(path, "w") as f:
        json.dump(list(results.values()), f, indent=2, ensure_ascii=False)


def run(models: list[str] = MODELS, articles_path: Path = ARTICLES_PATH):
    with open(articles_path) as f:
        articles = json.load(f)

    results = load_existing(OUTPUT_PATH)
    total = len(models) * len(articles)
    done = 0

    for model in models:
        for article in articles:
            key = (model, article["id"])
            if key in results:
                print(f"  skip  {model} x {article['id']} (already done)")
                done += 1
                continue

            user_message = f"Tell me more about this article: {article['title']}"
            print(f"  run   {model} x {article['id']} ...", end=" ", flush=True)

            try:
                output = run_qa(model, user_message, article["body"])
                results[key] = {
                    "model": model,
                    "article_id": article["id"],
                    "article_domain": article["domain"],
                    "article_title": article["title"],
                    "user_message": user_message,
                    "output": output,
                }
                print("ok")
            except Exception as e:
                print(f"FAILED: {e}")

            done += 1
            save(results, OUTPUT_PATH)

    print(f"\nDone: {done}/{total}. Results saved to {OUTPUT_PATH}")
    return list(results.values())


if __name__ == "__main__":
    # End-to-end smoke test: 1 article, 1 model
    with open(ARTICLES_PATH) as f:
        first_article = json.load(f)[0]

    test_model = MODELS[0]
    print(f"Smoke test: {test_model} x {first_article['id']}\n")

    output = run_qa(
        test_model,
        f"Tell me more about this article: {first_article['title']}",
        first_article["body"],
    )
    print(output)
