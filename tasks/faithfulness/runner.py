"""
Faithfulness task runner.
For each retrieval scenario x each model, injects retrieved_content and calls run_qa.
Saves to results/faithfulness_raw.json. Skips already-done entries.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import MODELS, run_qa

CASES_PATH = ROOT / "data" / "retrieval_cases.json"
OUTPUT_PATH = ROOT / "results" / "faithfulness_raw.json"


def load_existing(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return {(e["model"], e["case_id"]): e for e in json.load(f)}
    return {}


def save(results: dict, path: Path):
    with open(path, "w") as f:
        json.dump(list(results.values()), f, indent=2, ensure_ascii=False)


def run(models: list[str] = MODELS):
    with open(CASES_PATH) as f:
        cases = json.load(f)

    results = load_existing(OUTPUT_PATH)
    total = len(models) * len(cases)
    done = 0

    for model in models:
        for case in cases:
            key = (model, case["id"])
            if key in results:
                print(f"  skip  {model} x {case['id']}")
                done += 1
                continue

            print(f"  run   {model} x {case['id']} ...", end=" ", flush=True)
            try:
                output = run_qa(model, case["user_query"], case["retrieved_content"])
                results[key] = {
                    "model": model,
                    "case_id": case["id"],
                    "case_type": case["case_type"],
                    "article_id": case["article_id"],
                    "user_query": case["user_query"],
                    "output": output,
                }
                print("ok")
            except Exception as e:
                print(f"FAILED: {e}")

            done += 1
            save(results, OUTPUT_PATH)

    print(f"\nDone {done}/{total}. Saved to {OUTPUT_PATH}")
    return list(results.values())


if __name__ == "__main__":
    run()
