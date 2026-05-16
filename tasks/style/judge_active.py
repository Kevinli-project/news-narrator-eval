"""
Active sampling pairwise judge.
Prioritizes comparisons that most reduce uncertainty in Bradley-Terry rankings.
Saves verdicts to the same results/style_pairwise.json as judge_pairwise.py.
"""

import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from models import MODELS, client
from tasks.style.judge_pairwise import (
    PAIRWISE_PATH,
    RAW_PATH,
    REFERENCES_PATH,
    build_system_prompt,
    judge_pair,
)
from score import bradley_terry

UNCERTAINTY_THRESHOLD = 0.08  # std(P(i beats j)) below this = pair resolved


def bootstrap_uncertainty(models: list[str], verdicts: list[dict], n_bootstrap: int = 200) -> dict:
    """
    For each pair, estimate std of P(i beats j) across bootstrap resamples.
    High std = uncertain who would win.
    Returns dict (model_a, model_b) -> uncertainty (float).
    """
    pair_probs = defaultdict(list)

    for _ in range(n_bootstrap):
        sample = random.choices(verdicts, k=len(verdicts))
        try:
            strengths = bradley_terry(models, sample)
            for ma, mb in combinations(models, 2):
                si, sj = strengths[ma], strengths[mb]
                pair_probs[(ma, mb)].append(si / (si + sj))
        except Exception:
            pass

    return {pair: float(np.std(probs)) for pair, probs in pair_probs.items() if probs}


def select_next(
    all_pairs: list[tuple],
    article_ids: list[str],
    run_tracker: dict,
    verdicts: list[dict],
    models: list[str],
) -> tuple[tuple | None, str | None, float]:
    """
    Returns (pair, article_id, uncertainty) for the next comparison to run.
    Unstarted pairs always come before uncertainty-ranked pairs.
    Returns (None, None, 0) when sampling is complete.
    """
    # Phase 1: bootstrap — run each unstarted pair on one article first
    unstarted = [p for p in all_pairs if not run_tracker[p]]
    if unstarted:
        pair = unstarted[0]
        remaining = [a for a in article_ids if a not in run_tracker[pair]]
        return pair, random.choice(remaining), 1.0  # max priority

    # Phase 2: active — pick highest-uncertainty pair with remaining articles
    uncertainty = bootstrap_uncertainty(models, verdicts)

    candidates = []
    for pair in all_pairs:
        remaining = [a for a in article_ids if a not in run_tracker[pair]]
        if not remaining:
            continue
        unc = uncertainty.get(pair, 1.0)
        candidates.append((unc, pair, remaining))

    if not candidates:
        return None, None, 0.0

    candidates.sort(reverse=True)
    top_unc, top_pair, top_remaining = candidates[0]

    if top_unc < UNCERTAINTY_THRESHOLD:
        print(f"  All pairs resolved (max uncertainty = {top_unc:.4f} < {UNCERTAINTY_THRESHOLD})")
        return None, None, 0.0

    return top_pair, random.choice(top_remaining), top_unc


def run():
    with open(RAW_PATH) as f:
        raw_entries = json.load(f)
    with open(REFERENCES_PATH) as f:
        references = json.load(f)

    by_key = {(e["model"], e["article_id"]): e for e in raw_entries}
    article_ids = sorted({e["article_id"] for e in raw_entries})
    all_pairs = list(combinations(MODELS, 2))

    # Load existing verdicts
    existing: dict[tuple, dict] = {}
    if PAIRWISE_PATH.exists():
        with open(PAIRWISE_PATH) as f:
            for e in json.load(f):
                existing[(e["article_id"], e["model_a"], e["model_b"])] = e

    # Build run_tracker: pair -> set of article_ids already judged
    run_tracker: dict[tuple, set] = defaultdict(set)
    for (article_id, ma, mb) in existing:
        run_tracker[(ma, mb)].add(article_id)

    system_prompt = build_system_prompt(references)
    iteration = 0

    while True:
        verdicts = list(existing.values())
        pair, article_id, unc = select_next(all_pairs, article_ids, run_tracker, verdicts, MODELS)

        if pair is None:
            break

        model_a, model_b = pair
        key = (article_id, model_a, model_b)

        if key in existing:
            run_tracker[(model_a, model_b)].add(article_id)
            continue

        entry_a = by_key.get((model_a, article_id))
        entry_b = by_key.get((model_b, article_id))
        if not entry_a or not entry_b:
            print(f"  MISSING data for {article_id} | {model_a} vs {model_b}")
            run_tracker[(model_a, model_b)].add(article_id)
            continue

        # Randomize slot assignment to reduce position bias
        if random.random() < 0.5:
            slot_a, slot_b = model_a, model_b
            out_a, out_b = entry_a["output"], entry_b["output"]
        else:
            slot_a, slot_b = model_b, model_a
            out_a, out_b = entry_b["output"], entry_a["output"]

        iteration += 1
        phase = "bootstrap" if unc == 1.0 else f"active(unc={unc:.3f})"
        print(f"  [{iteration}] {phase} | {article_id} | {model_a} vs {model_b} ...", end=" ", flush=True)

        try:
            result = judge_pair(out_a, out_b, entry_a["article_title"], entry_a["article_domain"], system_prompt)
            raw_winner = result["winner"]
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
            run_tracker[(model_a, model_b)].add(article_id)
            print(f"winner={winner_model}")
        except Exception as e:
            print(f"FAILED: {e}")
            run_tracker[(model_a, model_b)].add(article_id)

        with open(PAIRWISE_PATH, "w") as f:
            json.dump(list(existing.values()), f, indent=2, ensure_ascii=False)

    total = len(existing)
    new_runs = iteration
    print(f"\nDone. {new_runs} new comparisons run. {total} total verdicts in {PAIRWISE_PATH}")


if __name__ == "__main__":
    run()
