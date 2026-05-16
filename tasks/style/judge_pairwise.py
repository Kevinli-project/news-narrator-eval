"""
Pairwise style judge.
For each article x model-pair, asks the judge which output is more Cleo-like.
Saves verdicts to results/style_pairwise.json.
"""

import json
import random
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import MODELS, client

JUDGE_MODEL = "anthropic/claude-sonnet-4.6"

RAW_PATH = ROOT / "results" / "style_raw.json"
PAIRWISE_PATH = ROOT / "results" / "style_pairwise.json"
REFERENCES_PATH = ROOT / "data" / "judge_references.json"

CRITERIA = """
Goal: Choose the response that best creates the "Cleo effect":
clear, curious, human-centered, emotionally calibrated, and constructively forward-looking.

First classify the article tone:
- Light / fun / human-interest
- Technical / science / business
- Serious / tragic / safety-critical
- Political / geopolitical / high-stakes

Core criteria:
- Uses plain, conversational language; jargon is defined immediately if used.
- Respects reader intelligence without assuming prior knowledge.
- Makes technical or abstract ideas concrete and easy to visualize.
- Flows naturally from section to section.
- Clearly explains why the topic matters to ordinary people.
- Helps the audience feel informed rather than overwhelmed.
- Frames the future as something humans can understand or shape, when appropriate.
- Calibrates emotional tone to the seriousness of the topic.
- Feels natural and earned, not like it is forcing a style template.

Penalize:
- Forced optimism, especially in tragic or serious stories.
- Cute analogies that distract from the gravity of the topic, or don't make sense.
- Extra sections or details that make the answer feel longer without improving understanding.
- A motivational ending that feels unearned.

Decision rule:
Pick the response that gives the better audience experience:
clearer understanding, better and suitable emotional fit, more useful context, and a more natural sense of curiosity or agency.
We want something editorially trustworthy in a Cleo-inspired way.
""".strip()

PAIRWISE_INSTRUCTION = """
Compare Response A and Response B.

Before choosing, check:
1. Which response is better emotionally calibrated?
2. Which response does not have any analogy, joke, or hopeful ending that's inappropriate for the topic?
3. Which response would a real viewer trust more?

Return ONLY valid JSON in exactly this format:
{
  "article_tone": "...",
  "response_a_strength": "...",
  "response_a_biggest_issue": "...",
  "response_b_strength": "...",
  "response_b_biggest_issue": "...",
  "winner": "A" | "B" | "tie",
  "reason": "..."
}"""


def build_system_prompt(references: list[dict]) -> str:
    ref_text = ""
    for r in references:
        ref_text += f"\n--- Reference example ({r['domain']}) ---\n{r['response']}\n"

    return f"""You are an expert evaluator assessing how well AI responses create the "Cleo effect" — editorially trustworthy in a Cleo-inspired way.

Here are two reference examples of the target style:
{ref_text}

{CRITERIA}"""


def build_user_prompt(output_a: str, output_b: str, article_title: str, article_domain: str) -> str:
    return f"""Article: {article_title} (domain: {article_domain})

--- Response A ---
{output_a}

--- Response B ---
{output_b}

{PAIRWISE_INSTRUCTION}"""


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def judge_pair(output_a: str, output_b: str, article_title: str, article_domain: str, system_prompt: str) -> dict:
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(output_a, output_b, article_title, article_domain)},
        ],
    )
    return extract_json(response.choices[0].message.content)


def run():
    with open(RAW_PATH) as f:
        raw_entries = json.load(f)

    with open(REFERENCES_PATH) as f:
        references = json.load(f)

    # Index by (model, article_id)
    by_key = {(e["model"], e["article_id"]): e for e in raw_entries}
    article_ids = sorted({e["article_id"] for e in raw_entries})

    existing = {}
    if PAIRWISE_PATH.exists():
        with open(PAIRWISE_PATH) as f:
            for e in json.load(f):
                existing[(e["article_id"], e["model_a"], e["model_b"])] = e

    system_prompt = build_system_prompt(references)

    for article_id in article_ids:
        for model_a, model_b in combinations(MODELS, 2):
            key = (article_id, model_a, model_b)
            if key in existing:
                print(f"  skip  {article_id} | {model_a} vs {model_b}")
                continue

            entry_a = by_key.get((model_a, article_id))
            entry_b = by_key.get((model_b, article_id))
            if not entry_a or not entry_b:
                print(f"  MISSING data for {article_id} | {model_a} vs {model_b}")
                continue

            # Randomize which model gets slot A to reduce position bias
            if random.random() < 0.5:
                slot_a, slot_b = model_a, model_b
                out_a, out_b = entry_a["output"], entry_b["output"]
            else:
                slot_a, slot_b = model_b, model_a
                out_a, out_b = entry_b["output"], entry_a["output"]

            print(f"  judge {article_id} | {model_a} vs {model_b} ...", end=" ", flush=True)
            try:
                result = judge_pair(
                    out_a, out_b,
                    entry_a["article_title"], entry_a["article_domain"],
                    system_prompt,
                )
                raw_winner = result["winner"]  # "A" | "B" | "tie"
                if raw_winner == "tie":
                    winner_model = "tie"
                elif raw_winner == "A":
                    winner_model = slot_a
                else:
                    winner_model = slot_b

                existing[key] = {
                    "article_id": article_id,
                    "article_domain": entry_a["article_domain"],
                    "article_title": entry_a["article_title"],
                    "model_a": model_a,
                    "model_b": model_b,
                    "slot_a": slot_a,
                    "slot_b": slot_b,
                    "winner": raw_winner,
                    "winner_model": winner_model,
                    "article_tone": result.get("article_tone", ""),
                    "response_a_strength": result.get("response_a_strength", ""),
                    "response_a_biggest_issue": result.get("response_a_biggest_issue", ""),
                    "response_b_strength": result.get("response_b_strength", ""),
                    "response_b_biggest_issue": result.get("response_b_biggest_issue", ""),
                    "reason": result.get("reason", ""),
                }
                print(f"winner={winner_model}")
            except Exception as e:
                print(f"FAILED: {e}")

            with open(PAIRWISE_PATH, "w") as f:
                json.dump(list(existing.values()), f, indent=2, ensure_ascii=False)

    print(f"\nJudged {len(existing)} pairs. Saved to {PAIRWISE_PATH}")
    return list(existing.values())


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        with open(RAW_PATH) as f:
            raw_entries = json.load(f)
        with open(REFERENCES_PATH) as f:
            references = json.load(f)
        by_key = {(e["model"], e["article_id"]): e for e in raw_entries}
        first_article = raw_entries[0]["article_id"]
        model_a, model_b = MODELS[0], MODELS[1]
        entry_a = by_key[(model_a, first_article)]
        entry_b = by_key[(model_b, first_article)]
        system_prompt = build_system_prompt(references)
        print(f"Smoke test: {first_article} | {model_a} vs {model_b}\n")
        result = judge_pair(
            entry_a["output"], entry_b["output"],
            entry_a["article_title"], entry_a["article_domain"],
            system_prompt,
        )
        print(f"Article tone:  {result.get('article_tone', '')}")
        print(f"A strength:    {result.get('response_a_strength', '')}")
        print(f"A issue:       {result.get('response_a_biggest_issue', '')}")
        print(f"B strength:    {result.get('response_b_strength', '')}")
        print(f"B issue:       {result.get('response_b_biggest_issue', '')}")
        print(f"Winner:        {result['winner']}")
        print(f"Reason:        {result['reason']}")
    else:
        run()
