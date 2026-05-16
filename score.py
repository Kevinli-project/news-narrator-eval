"""
Aggregates pairwise style verdicts into a Bradley-Terry ranking.
Reads results/style_pairwise.json, prints ratings and per-article breakdown.
"""

import json
from pathlib import Path

import numpy as np

PAIRWISE_PATH = Path(__file__).parent / "results" / "style_pairwise.json"

SHORT = {
    "openai/gpt-4.1-mini":                      "GPT-4.1-mini",
    "x-ai/grok-4.3":                             "Grok-4.3",
    "google/gemini-3.1-flash-lite":              "Gemini-3.1-FL",
    "deepseek/deepseek-v4-flash":                "DeepSeek-V4-Flash",
    "mistralai/mistral-small-2603":              "Mistral-Small4",
    "mistralai/mistral-small-2603:no-reasoning": "Mistral-Small4-NR",
}


def bradley_terry(models: list[str], verdicts: list[dict], max_iter: int = 1000, tol: float = 1e-8) -> dict[str, float]:
    """
    Fit Bradley-Terry via the MM (minorization-maximization) algorithm.
    Handles ties by splitting them as 0.5 wins each.
    Returns dict of model -> strength (normalized so they sum to 1).
    """
    n = len(models)
    idx = {m: i for i, m in enumerate(models)}

    wins = np.zeros(n)
    comparisons = np.zeros((n, n))  # comparisons[i][j] = times i faced j

    for v in verdicts:
        i, j = idx[v["model_a"]], idx[v["model_b"]]
        comparisons[i][j] += 1
        comparisons[j][i] += 1
        w = v["winner_model"]
        if w == "tie":
            wins[i] += 0.5
            wins[j] += 0.5
        elif w == v["model_a"]:
            wins[i] += 1
        else:
            wins[j] += 1

    strength = np.ones(n)
    for _ in range(max_iter):
        new_strength = np.zeros(n)
        for i in range(n):
            denom = sum(comparisons[i][j] / (strength[i] + strength[j]) for j in range(n) if j != i)
            new_strength[i] = wins[i] / denom if denom > 0 else strength[i]
        new_strength /= new_strength.sum()
        if np.max(np.abs(new_strength - strength)) < tol:
            break
        strength = new_strength

    return {models[i]: float(strength[i]) for i in range(n)}


def print_results(verdicts: list[dict]) -> None:
    models = list(dict.fromkeys(
        m for v in verdicts for m in (v["model_a"], v["model_b"])
    ))

    # Bradley-Terry ratings
    ratings = bradley_terry(models, verdicts)
    ranked = sorted(ratings.items(), key=lambda x: -x[1])

    print("=== Bradley-Terry Ratings ===")
    print(f"{'Rank':<6}{'Model':<22}{'Strength':>10}{'Wins':>8}{'Losses':>8}{'Ties':>6}")
    print("-" * 60)

    win_counts = {m: 0 for m in models}
    loss_counts = {m: 0 for m in models}
    tie_counts = {m: 0 for m in models}
    for v in verdicts:
        w = v["winner_model"]
        if w == "tie":
            tie_counts[v["model_a"]] += 1
            tie_counts[v["model_b"]] += 1
        elif w == v["model_a"]:
            win_counts[v["model_a"]] += 1
            loss_counts[v["model_b"]] += 1
        else:
            win_counts[v["model_b"]] += 1
            loss_counts[v["model_a"]] += 1

    for rank, (model, strength) in enumerate(ranked, 1):
        print(f"{rank:<6}{SHORT[model]:<22}{strength:>10.4f}{win_counts[model]:>8}{loss_counts[model]:>8}{tie_counts[model]:>6}")

    # Per-article breakdown
    print("\n=== Per-Article Verdicts ===")
    articles = sorted({v["article_id"] for v in verdicts})
    for article_id in articles:
        avs = [v for v in verdicts if v["article_id"] == article_id]
        title = avs[0]["article_title"]
        print(f"\n{article_id} — {title}")
        for v in avs:
            a, b, w = SHORT[v["model_a"]], SHORT[v["model_b"]], v["winner_model"]
            winner_label = SHORT.get(w, w)
            print(f"  {a} vs {b}: {winner_label}")
            print(f"    → {v['reason']}")


if __name__ == "__main__":
    with open(PAIRWISE_PATH) as f:
        verdicts = json.load(f)
    print_results(verdicts)
