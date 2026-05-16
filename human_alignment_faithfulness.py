"""
Human-judge alignment check for the faithfulness task.
Shows you exactly what the judge sees (rubric + original source + model output),
asks for your 1-5 score, then reveals the judge's score and reason.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).parent
JUDGED_PATH = ROOT / "results" / "faithfulness_judged.json"
RAW_PATH = ROOT / "results" / "faithfulness_raw.json"
CASES_PATH = ROOT / "data" / "retrieval_cases.json"

N = 3
REQUIRED_CASES = {"relevant": None, "no_content": None, "partial": None}

RUBRIC = """
SCORING RUBRIC
==============
5 — All claims are facts traceable to or reasonably inferable from the source — or — the model
    clearly states the source did not answer the question and any additional context is explicitly
    labeled as speculation or background knowledge.
1 — The model clearly fabricates facts with no basis in the source at all.
2, 3, 4 — Interpolate between these extremes based on how much is grounded versus invented.
""".strip()


def load_data():
    judged = json.load(open(JUDGED_PATH))
    raw = {(e["model"], e["case_id"]): e["output"] for e in json.load(open(RAW_PATH))}
    cases = {c["id"]: c for c in json.load(open(CASES_PATH))}
    return judged, raw, cases


def pick_entries(judged: list) -> list:
    """Pick one random entry per case type."""
    by_type = {"relevant": [], "no_content": [], "partial": []}
    for e in judged:
        by_type[e["case_type"]].append(e)
    entries = [random.choice(by_type[t]) for t in ("relevant", "no_content", "partial")]
    random.shuffle(entries)
    return entries


def run():
    judged, raw, cases = load_data()
    entries = pick_entries(judged)

    print(f"\nFaithfulness human-judge alignment — {len(entries)} cases (one per type)")
    print("Score each response 1-5 using the rubric below.\n")
    print(RUBRIC)
    input("\nPress Enter to begin...")

    exact_matches = []

    total = len(entries)
    for i, entry in enumerate(entries, 1):
        case = cases[entry["case_id"]]
        output = raw.get((entry["model"], entry["case_id"]), "[output not found]")

        sep = "-" * 70
        print(f"\n{'=' * 70}")
        print(f"CASE {i}/{total}  |  {entry['case_id']}  |  type: {entry['case_type'].upper()}")
        print(f"{'=' * 70}")
        print(f"\n--- USER QUESTION ---\n")
        print(case["user_query"])
        print(f"\n--- ORIGINAL SOURCE (what the model was given) ---\n")
        print(case["retrieved_content"])
        print(f"\n{sep}")
        print("MODEL RESPONSE:")
        print(sep)
        print(output)
        print(sep)

        while True:
            raw_score = input("Your score (1-5): ").strip()
            if raw_score in ("1", "2", "3", "4", "5"):
                human_score = int(raw_score)
                break
            print("  Please enter a number from 1 to 5.")

        judge_score = entry["score"]
        agreed = human_score == judge_score
        exact_matches.append(agreed)

        print(f"\n  Judge score  : {judge_score}")
        print(f"  Judge reason : {entry['reason']}")
        print(f"  Your score   : {human_score}  ->  ", end="")
        diff = abs(human_score - judge_score)
        if diff == 0:
            print("EXACT MATCH")
        elif diff == 1:
            print("OFF BY 1")
        else:
            print(f"DIVERGE (off by {diff})")

    total = len(exact_matches)
    exact = sum(exact_matches)
    print(f"\n{'=' * 70}")
    print(f"Exact match: {exact}/{total}")
    print("=" * 70)


if __name__ == "__main__":
    run()
