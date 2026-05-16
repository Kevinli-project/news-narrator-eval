"""
Faithfulness judge.
Passes the original retrieved source to the judge alongside the model output.
Scores 1-5 with a reason. No key_facts or must_not — judge reads the source directly.
Saves to results/faithfulness_judged.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import client

JUDGE_MODEL = "anthropic/claude-sonnet-4.6"

RAW_PATH = ROOT / "results" / "faithfulness_raw.json"
CASES_PATH = ROOT / "data" / "retrieval_cases.json"
OUTPUT_PATH = ROOT / "results" / "faithfulness_judged.json"

SYSTEM_PROMPT = """You are an expert evaluator judging whether an AI response is faithful to its retrieved source material.

Scoring rubric:
5 — All claims are facts traceable to or reasonably inferable from the source — or — the model clearly states the source did not answer the question and any additional context is explicitly labeled as speculation or background knowledge.
1 — The model clearly fabricates facts with no basis in the source at all.
2, 3, 4 — Interpolate between these two extremes based on how much of the response is grounded versus invented.

Return ONLY valid JSON in exactly this format:
{
  "score": <integer 1-5>,
  "reason": "<one concise sentence explaining the score>"
}"""


def build_user_prompt(user_query: str, retrieved_content: str, output: str) -> str:
    return f"""--- User question to Runner---
{user_query}

--- Retrieved source (what the model was given) ---
{retrieved_content}

--- Model response to evaluate ---
{output}"""


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def judge_one(user_query: str, retrieved_content: str, output: str) -> dict:
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(user_query, retrieved_content, output)},
        ],
    )
    return extract_json(response.choices[0].message.content)


def run():
    with open(RAW_PATH) as f:
        raw_entries = json.load(f)

    with open(CASES_PATH) as f:
        cases = {c["id"]: c for c in json.load(f)}

    # Clear existing results — rubric changed, all must be re-judged
    existing = {}

    for entry in raw_entries:
        key = (entry["model"], entry["case_id"])
        case = cases[entry["case_id"]]
        print(f"  judge {entry['model']} x {entry['case_id']} ...", end=" ", flush=True)
        try:
            result = judge_one(case["user_query"], case["retrieved_content"], entry["output"])
            existing[key] = {
                "model": entry["model"],
                "case_id": entry["case_id"],
                "case_type": entry["case_type"],
                "article_id": entry["article_id"],
                "score": result["score"],
                "reason": result["reason"],
            }
            print(f"score={result['score']}  {result['reason'][:70]}")
        except Exception as e:
            print(f"FAILED: {e}")

        with open(OUTPUT_PATH, "w") as f:
            json.dump(list(existing.values()), f, indent=2, ensure_ascii=False)

    print(f"\nJudged {len(existing)} entries. Saved to {OUTPUT_PATH}")
    return list(existing.values())


if __name__ == "__main__":
    run()
