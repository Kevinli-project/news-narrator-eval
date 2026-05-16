"""
Style task judge.
Scores each model output in results/style_raw.json against the Cleo rubric.
Saves scores to results/style_judged.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import client

JUDGE_MODEL = "anthropic/claude-sonnet-4.6"  # different family from tested models

RAW_PATH = ROOT / "results" / "style_raw.json"
JUDGED_PATH = ROOT / "results" / "style_judged.json"
REFERENCES_PATH = ROOT / "data" / "judge_references.json"

DIMENSIONS = {
    "plain_language":        "Plain conversational language; jargon defined immediately if used.",
    "reader_respect":        "Respects reader intelligence without assuming prior knowledge.",
    "concrete_ideas":        "Technical ideas made concrete and easy to visualise.",
    "flow":                  "Each section flows naturally into the next.",
    "relevance":             "Clearly communicates why this topic matters to ordinary people.",
    "hopeful_tone":          "Constructive and hopeful tone without ignoring risk or uncertainty.",
    "not_overwhelming":      "Audience feels informed, not overwhelmed.",
    "agency":                "Frames the future as something humans can shape.",
    "emotional_calibration": "Emotional tone is calibrated to the seriousness of the topic.",
    "cleo_likeness":         "Overall Cleo likeness: clarity, curiosity, optimism, human relevance.",
}


def build_judge_prompt(references: list[dict]) -> str:
    ref_text = ""
    for r in references:
        ref_text += f"\n--- Reference example ({r['domain']}) ---\n{r['response']}\n"

    dimensions_text = "\n".join(
        f'  "{k}": <1-5>  # {desc}' for k, desc in DIMENSIONS.items()
    )

    return f"""You are an expert evaluator assessing how well an AI response imitates Cleo Abram's communication style.

Here are two reference examples of the target style:
{ref_text}

Score the response below on each dimension from 1 (poor) to 5 (excellent).
Respond ONLY with valid JSON in exactly this format:
{{
  "scores": {{
{dimensions_text}
  }},
  "reasoning": "<one short paragraph explaining your scores>"
}}"""


def extract_json(text: str) -> dict:
    """Parse JSON from plain text or markdown code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def judge_one(output: str, system_prompt: str) -> dict:
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Response to evaluate:\n\n{output}"},
        ],
    )
    return extract_json(response.choices[0].message.content)


def run():
    with open(RAW_PATH) as f:
        raw_entries = json.load(f)

    with open(REFERENCES_PATH) as f:
        references = json.load(f)

    existing = {}
    if JUDGED_PATH.exists():
        with open(JUDGED_PATH) as f:
            for e in json.load(f):
                existing[(e["model"], e["article_id"])] = e

    judge_prompt = build_judge_prompt(references)

    for entry in raw_entries:
        key = (entry["model"], entry["article_id"])
        if key in existing:
            print(f"  skip  {entry['model']} x {entry['article_id']} (already judged)")
            continue

        print(f"  judge {entry['model']} x {entry['article_id']} ...", end=" ", flush=True)
        try:
            result = judge_one(entry["output"], judge_prompt)
            scores = result["scores"]
            total = sum(scores.values())
            existing[key] = {
                **entry,
                "scores": scores,
                "total": total,
                "reasoning": result.get("reasoning", ""),
            }
            print(f"total={total}/50")
        except Exception as e:
            print(f"FAILED: {e}")

        with open(JUDGED_PATH, "w") as f:
            json.dump(list(existing.values()), f, indent=2, ensure_ascii=False)

    print(f"\nJudged {len(existing)} entries. Saved to {JUDGED_PATH}")
    return list(existing.values())


if __name__ == "__main__":
    # End-to-end smoke test: judge the first entry in style_raw.json
    if not RAW_PATH.exists():
        print(f"No raw results found at {RAW_PATH}. Run runner.py first.")
        sys.exit(1)

    with open(RAW_PATH) as f:
        raw_entries = json.load(f)

    with open(REFERENCES_PATH) as f:
        references = json.load(f)

    first = raw_entries[0]
    judge_prompt = build_judge_prompt(references)

    print(f"Smoke test: judging {first['model']} x {first['article_id']}\n")
    result = judge_one(first["output"], judge_prompt)
    scores = result["scores"]
    total = sum(scores.values())

    print(f"Total: {total}/50")
    for dim, score in scores.items():
        print(f"  {dim:<25} {score}/5")
    print(f"\nReasoning: {result.get('reasoning', '')}")
