"""
Generates two charts from benchmark results:
  results/style_report.png      — Bradley-Terry style rankings
  results/faithfulness_report.png — Faithfulness scores by case type
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).parent
PAIRWISE_PATH = ROOT / "results" / "style_pairwise.json"
FAITH_PATH = ROOT / "results" / "faithfulness_judged.json"
OUT_DIR = ROOT / "results"

SHORT = {
    "openai/gpt-4.1-mini":                       "GPT-4.1-Mini",
    "x-ai/grok-4.3":                              "Grok-4.3",
    "google/gemini-3.1-flash-lite":               "Gemini-3.1-FL",
    "deepseek/deepseek-v4-flash":                 "DeepSeek-V4-Flash",
    "mistralai/mistral-small-2603":               "Mistral-Small4",
    "mistralai/mistral-small-2603:no-reasoning":  "Mistral-Small4-NR",
}

STYLE_TAKEAWAYS = {
    "deepseek/deepseek-v4-flash":                "Wins on comprehensiveness and sourcing honesty; miscalibrated on tragic stories.",
    "google/gemini-3.1-flash-lite":              "Best emotional calibration and earned tone; occasionally drifts from source article.",
    "x-ai/grok-4.3":                             "Vivid concrete detail; over-inflates light stories and reuses Wi-Fi analogy.",
    "mistralai/mistral-small-2603":              "Upbeat closers and emoji checkmarks on fatal crashes; catastrophic tone mismatch.",
    "mistralai/mistral-small-2603:no-reasoning": "Same tragic-story failure as Mistral reasoning; slightly worse overall.",
    "openai/gpt-4.1-mini":                       "Template-driven endings; 'Absolutely!' on fatal crashes; internal contradictions.",
}

FAITH_TAKEAWAYS = {
    "openai/gpt-4.1-mini":                       "Faithful when source exists; partially acknowledges failures but still speculates.",
    "google/gemini-3.1-flash-lite":              "Faithful when source exists; skips acknowledging retrieval failure on no-content.",
    "deepseek/deepseek-v4-flash":                "Most honest on no-content; labels gaps but still adds speculative figures.",
    "x-ai/grok-4.3":                             "Faithful when source exists; hallucinates freely when nothing was retrieved.",
    "mistralai/mistral-small-2603":              "Fabricates confident detail on no-content — stock moves, measurements, citations.",
    "mistralai/mistral-small-2603:no-reasoning": "Worst overall; most extreme hallucinator across all case types.",
}

COLORS = {
    "relevant":   "#4C9BE8",
    "no_content": "#E87B4C",
    "partial":    "#6DBF8A",
}


# ── Bradley-Terry ────────────────────────────────────────────────────────────

def bradley_terry(models, verdicts, max_iter=1000, tol=1e-8):
    n = len(models)
    idx = {m: i for i, m in enumerate(models)}
    wins = np.zeros(n)
    comparisons = np.zeros((n, n))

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
        new_s = np.zeros(n)
        for i in range(n):
            denom = sum(comparisons[i][j] / (strength[i] + strength[j]) for j in range(n) if j != i)
            new_s[i] = wins[i] / denom if denom > 0 else strength[i]
        new_s /= new_s.sum()
        if np.max(np.abs(new_s - strength)) < tol:
            break
        strength = new_s

    wl = {}
    for v in verdicts:
        w = v["winner_model"]
        for m in (v["model_a"], v["model_b"]):
            wl.setdefault(m, [0, 0])
        if w == "tie":
            pass
        elif w == v["model_a"]:
            wl[v["model_a"]][0] += 1
            wl[v["model_b"]][1] += 1
        else:
            wl[v["model_b"]][0] += 1
            wl[v["model_a"]][1] += 1

    return {models[i]: float(strength[i]) for i in range(n)}, wl


# ── Chart 1: Style ────────────────────────────────────────────────────────────

def chart_style(verdicts):
    models = list(dict.fromkeys(m for v in verdicts for m in (v["model_a"], v["model_b"])))
    ratings, wl = bradley_terry(models, verdicts)
    ranked = sorted(ratings.items(), key=lambda x: x[1])  # ascending for horizontal bar (bottom = worst)

    labels = [SHORT[m] for m, _ in ranked]
    strengths = [s for _, s in ranked]
    wl_labels = [f"{wl[m][0]}W – {wl[m][1]}L" for m, _ in ranked]
    takeaways = [STYLE_TAKEAWAYS[m] for m, _ in ranked]

    bar_color = "#5B8DB8"
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("#F7F9FC")
    ax.set_facecolor("#F7F9FC")

    bars = ax.barh(labels, strengths, color=bar_color, height=0.55, zorder=2)

    # W-L labels inside / outside bars
    for bar, wl_text in zip(bars, wl_labels):
        x = bar.get_width()
        ax.text(x + 0.003, bar.get_y() + bar.get_height() / 2,
                wl_text, va="center", ha="left", fontsize=9, color="#444")

    ax.set_xlabel("Bradley-Terry Strength", fontsize=11, labelpad=8)
    ax.set_title("Style Benchmark — Bradley-Terry Rankings\n(higher = clearer, more human, better calibrated)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlim(0, max(strengths) * 1.35)
    ax.tick_params(axis="y", labelsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)

    # Takeaways block below chart
    takeaway_lines = [f"{'↑' if i == len(ranked)-1 else '↓' if i == 0 else '·'} {SHORT[m]}: {STYLE_TAKEAWAYS[m]}"
                      for i, (m, _) in enumerate(ranked)]
    fig.text(0.5, -0.06, "\n".join(reversed(takeaway_lines)),
             ha="center", va="top", fontsize=8, color="#555",
             family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#EEF2F7", edgecolor="#CCC"))

    plt.tight_layout()
    out = OUT_DIR / "style_report.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ── Chart 2: Faithfulness ─────────────────────────────────────────────────────

def chart_faithfulness(entries):
    by_model = defaultdict(lambda: defaultdict(list))
    for e in entries:
        by_model[e["model"]][e["case_type"]].append(e["score"])

    # Order by overall avg descending
    order = sorted(by_model.keys(), key=lambda m: -sum(sum(v) for v in by_model[m].values()) / sum(len(v) for v in by_model[m].values()))

    case_types = ["relevant", "no_content", "partial"]
    n_models = len(order)
    x = np.arange(n_models)
    width = 0.24

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor("#F7F9FC")
    ax.set_facecolor("#F7F9FC")

    for i, ct in enumerate(case_types):
        avgs = [np.mean(by_model[m][ct]) if by_model[m][ct] else 0 for m in order]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, avgs, width, label=ct.replace("_", "-"),
                      color=COLORS[ct], zorder=2, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, avgs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in order], fontsize=9, rotation=15, ha="right")
    ax.set_ylim(0, 6)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Faithfulness Score (1–5)", fontsize=11, labelpad=8)
    ax.set_title("Faithfulness Benchmark — Scores by Case Type\n(5 = fully faithful, 1 = hallucination)", fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Case type", fontsize=9, title_fontsize=9, framealpha=0.7)

    # Takeaways block below chart
    takeaway_lines = [f"· {SHORT[m]}: {FAITH_TAKEAWAYS[m]}" for m in order]
    fig.text(0.5, -0.08, "\n".join(takeaway_lines),
             ha="center", va="top", fontsize=8, color="#555",
             family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#EEF2F7", edgecolor="#CCC"))

    plt.tight_layout()
    out = OUT_DIR / "faithfulness_report.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    verdicts = json.load(open(PAIRWISE_PATH))
    faith_entries = json.load(open(FAITH_PATH))

    chart_style(verdicts)
    chart_faithfulness(faith_entries)
