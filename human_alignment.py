"""
Human-judge alignment check.
Picks 3 random verdicts from style_pairwise.json, shows both outputs blind,
collects your pick, then reveals the judge's verdict and reports agreement.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PAIRWISE_PATH = ROOT / "results" / "style_pairwise.json"
RAW_PATH = ROOT / "results" / "style_raw.json"
N = 3


def load_outputs() -> dict:
    """Return {(model, article_id): output}."""
    entries = json.load(open(RAW_PATH))
    return {(e["model"], e["article_id"]): e["output"] for e in entries}


def pick_verdicts(n: int) -> list[dict]:
    verdicts = json.load(open(PAIRWISE_PATH))
    return random.sample(verdicts, min(n, len(verdicts)))


def show_pair(i: int, verdict: dict, outputs: dict) -> str:
    """Display both outputs; return human's pick ('A', 'B', or 'tie')."""
    out_a = outputs.get((verdict["slot_a"], verdict["article_id"]), "[output not found]")
    out_b = outputs.get((verdict["slot_b"], verdict["article_id"]), "[output not found]")

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"COMPARISON {i}/{N}")
    print(f"Article : {verdict['article_title']} ({verdict['article_domain']})")
    print(sep)
    print("\n--- RESPONSE A ---\n")
    print(out_a)
    print("\n--- RESPONSE B ---\n")
    print(out_b)
    print(sep)

    while True:
        pick = input("Your pick — A, B, or tie: ").strip().upper()
        if pick in ("A", "B", "TIE"):
            return "tie" if pick == "TIE" else pick
        print("  Please enter A, B, or tie.")


def reveal(verdict: dict, human_pick: str) -> bool:
    """Print judge verdict and return True if human agrees."""
    judge_winner = verdict["winner"]  # "A", "B", or "tie"
    judge_model = verdict["winner_model"]
    slot_a = verdict["slot_a"].split("/")[-1]
    slot_b = verdict["slot_b"].split("/")[-1]

    agreed = human_pick.lower() == judge_winner.lower()

    print(f"\n  Judge winner : {judge_winner}  ({judge_model.split('/')[-1]})")
    print(f"  Slot A was   : {slot_a}")
    print(f"  Slot B was   : {slot_b}")
    print(f"  Judge reason : {verdict['reason']}")
    print(f"  Your pick    : {human_pick}  ->  {'AGREE' if agreed else 'DISAGREE'}")
    return agreed


def run():
    outputs = load_outputs()
    verdicts = pick_verdicts(N)
    agreements = []

    print(f"\nHuman-judge alignment check — {N} random pairwise comparisons")
    print("Read both responses, then pick the one that feels more 'Cleo-like'.")
    print("(Cleo = clear, curious, human-centered, emotionally calibrated)\n")

    for i, verdict in enumerate(verdicts, 1):
        human_pick = show_pair(i, verdict, outputs)
        agreed = reveal(verdict, human_pick)
        agreements.append(agreed)

    total = len(agreements)
    matched = sum(agreements)
    print(f"\n{'=' * 70}")
    print(f"Alignment: {matched}/{total} ({100*matched//total}%)")
    print("=" * 70)


if __name__ == "__main__":
    run()
