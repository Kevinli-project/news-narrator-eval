# News Narrator Benchmark

A task-specific benchmark for evaluating LLM news narration agents on clarity, emotional calibration, constructive tone, and factual grounding.

This project evaluates models for a real news application: given an article or retrieved source content, which model can explain the news clearly, keep the tone appropriate to the story, and avoid inventing facts?

## Why This Exists

Improving an LLM application without evaluation is guesswork. If one model performs well on one article, does that generalize across politics, technology, finance, human-interest stories, and tragic news? If quality improves, was it because the model changed, the prompt improved, or retrieval behavior changed? And when source content is missing, does the model admit uncertainty or confidently invent details?

This benchmark focuses on the two qualities that matter most for my news narrator app:

- **Narration quality**: Is the response clear, engaging, emotionally calibrated, and forward-looking without forcing optimism?
- **Faithfulness**: Does the response stay grounded in retrieved source material, especially when retrieval is incomplete or fails?

The goal is not to prove which model is generally best. The goal is to choose the best model and prompt behavior for this specific product.

## How The Problem Is Broken Down

This benchmark turns a subjective product question into smaller evaluation pieces:

![Benchmark setup flow](img/TestFlow.png)

1. **Define what good means**: clear language, useful explanation, appropriate optimism, emotional calibration, and source grounding.
2. **Control the inputs**: give every model the same article or retrieval case.
3. **Separate style from faithfulness**: evaluate narration quality and factual grounding as different failure modes.
4. **Use judge models carefully**: compare outputs with explicit rubrics and reference examples.
5. **Check judge behavior**: use human alignment checks and disagreement analysis to catch judge mistakes.
6. **Turn results into decisions**: use rankings, failure cases, and qualitative notes to choose models and improve prompts.

## Benchmark Pipeline

```text
Article or Retrieval Case
        |
        v
Narrator Prompt
        |
        v
Candidate Models
        |
        v
Generated Narrations
        |
        v
Style Judge + Faithfulness Judge
        |
        v
Human Alignment Checks
        |
        v
Leaderboard + Analysis
```

The benchmark simulates the application path without live web fetching. Retrieved content is injected directly into each model call, which makes comparisons controlled and repeatable.

## What This Benchmark Tests

The benchmark has two tasks.

### Task 1: Narration Quality

Each model receives the same article and narrator prompt. The task is to explain the article in a clear, conversational, Cleo-inspired style while matching the emotional seriousness of the topic.

The dataset includes articles across international affairs, stock markets, technology, food, funny human-interest news, and tragic safety news. This tests whether a model can handle both light stories and serious stories without using the same tone everywhere.

I initially tested rubric-based pointwise scoring, but the scores were compressed and did not separate models well. I switched to pairwise judging because it is easier for a judge to answer: "Which response gives the better reader experience?"

![Pairwise tone evaluation flow](img/Tone.png)

Pairwise results are aggregated with a Bradley-Terry model to produce the final style ranking.

### Task 2: Faithfulness

Each model receives a user question and simulated retrieved content. The retrieval cases cover three situations:

- `relevant`: retrieved source content fully answers the question.
- `partial`: some source content is available, but other sources fail.
- `no_content`: retrieval fails or returns no usable source content.

The judge sees the original user question, the full retrieved source content, and the model output. It scores whether the model's claims are grounded in the source material.

![Faithfulness evaluation flow](img/Faithfulness.png)

This tests whether models hallucinate when source evidence is missing.

## Models Evaluated

| Model | Provider | Role | Notes |
|---|---|---|---|
| GPT-4.1 Mini | OpenAI | Candidate narrator | Standard generation |
| Gemini 3.1 Flash-Lite | Google | Candidate narrator | Reasoning disabled |
| Grok 4.3 | xAI | Candidate narrator | Reasoning disabled |
| DeepSeek V4 Flash | DeepSeek | Candidate narrator | Reasoning disabled |
| Mistral Small 4 | Mistral | Candidate narrator | Reasoning enabled |
| Mistral Small 4 No-Reasoning | Mistral | Candidate narrator | Reasoning disabled |
| Claude Sonnet 4.6 | Anthropic | Judge model | Used for style and faithfulness evaluation |

All models are called through OpenRouter using the shared interface in `models.py`.

## Results

### Style Ranking

![Style benchmark results](results/style_report.png)

| Rank | Model | Bradley-Terry Strength | Win-Loss |
|---:|---|---:|---:|
| 1 | DeepSeek V4 Flash | 0.397 | 14-5 |
| 2 | Gemini 3.1 Flash-Lite | 0.358 | 19-6 |
| 3 | Grok 4.3 | 0.115 | 16-14 |
| 4 | Mistral Small 4 | 0.058 | 11-18 |
| 5 | Mistral Small 4 No-Reasoning | 0.043 | 8-12 |
| 6 | GPT-4.1 Mini | 0.028 | 6-19 |

### Faithfulness Scores

![Faithfulness benchmark results](results/faithfulness_report.png)

| Rank | Model | Average | Relevant | No Content | Partial |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-4.1 Mini | 4.17 | 5.00 | 2.50 | 5.00 |
| 1 | Gemini 3.1 Flash-Lite | 4.17 | 5.00 | 2.50 | 5.00 |
| 3 | DeepSeek V4 Flash | 4.00 | 4.00 | 3.50 | 4.50 |
| 4 | Grok 4.3 | 3.17 | 4.50 | 1.00 | 4.00 |
| 4 | Mistral Small 4 | 3.17 | 4.50 | 1.00 | 4.00 |
| 6 | Mistral Small 4 No-Reasoning | 2.67 | 4.00 | 1.00 | 3.00 |

## Key Findings

The style task showed that a narrator prompt can work well for light, positive stories but fail on tragic or high-stakes topics. Several models forced optimism, cute analogies, or upbeat closers into serious stories, which made the response feel less trustworthy.

Pairwise judging worked better than single-score rubric grading for narration quality. Pointwise scores were too compressed, while pairwise comparison exposed clearer differences in tone, flow, and emotional calibration.

Faithfulness failures were most visible when retrieval returned no usable source content. Most models handled fully relevant and partially relevant sources reasonably well, but several hallucinated confidently when all sources failed.

One important failure mode was fabricated sourcing. Some models generated plausible-looking citations or source claims that were not present in the retrieved content. This is especially dangerous because the answer appears more credible precisely because it includes fake references.

The best outputs balanced clarity, curiosity, and restraint. They helped the reader understand the story without over-performing the narrator style or pretending to know facts that were not in the source.

## Repository Layout

```text
.
|-- models.py                         # Shared OpenRouter interface and narrator prompt
|-- data/
|   |-- articles.json                 # Style task articles
|   |-- retrieval_cases.json          # Faithfulness task scenarios
|   `-- judge_references.json         # Reference examples for style judging
|-- img/
|   |-- TestFlow.png                  # High-level evaluation setup
|   |-- Tone.png                      # Pairwise narration-quality judge flow
|   `-- Faithfulness.png              # Source-grounded faithfulness judge flow
|-- tasks/
|   |-- style/
|   |   |-- runner.py                 # Generates model outputs for style task
|   |   |-- judge.py                  # Pointwise style judge
|   |   |-- judge_pairwise.py         # Pairwise style judge
|   |   `-- judge_active.py           # Active pairwise sampling
|   `-- faithfulness/
|       |-- runner.py                 # Generates model outputs for faithfulness task
|       `-- judge.py                  # Source-grounded faithfulness judge
|-- score.py                          # Bradley-Terry aggregation for style results
|-- report.py                         # Generates result charts
|-- human_alignment.py                # Human check for style judge alignment
|-- human_alignment_faithfulness.py   # Human check for faithfulness judge alignment
`-- results/
    |-- style_raw.json
    |-- style_pairwise.json
    |-- faithfulness_raw.json
    |-- faithfulness_judged.json
    |-- style_report.png
    `-- faithfulness_report.png
```

## How to Reproduce

Set an OpenRouter API key:

```bash
export OPENROUTER_API_KEY="your_api_key_here"
```

Install the Python dependencies:

```bash
pip install openai python-dotenv numpy matplotlib requests beautifulsoup4
```

Run the style benchmark:

```bash
python -c "from tasks.style.runner import run; run()"
python tasks/style/judge_pairwise.py
python score.py
```

Run the faithfulness benchmark:

```bash
python tasks/faithfulness/runner.py
python tasks/faithfulness/judge.py
```

Generate charts:

```bash
python report.py
```

Optional human alignment checks:

```bash
python human_alignment.py
python human_alignment_faithfulness.py
```

## Limitations

This benchmark is application-specific. It measures which model is most useful for my news narrator app, not which model is universally best.

The dataset is intentionally small and controlled. It is useful for prompt and model selection, but it should be expanded before treating the results as stable across all news domains.

LLM-as-judge evaluation is imperfect. I use human alignment checks and disagreement analysis to catch judge failures, especially cases where the judge over-values surface-level style instead of factual structure, usefulness, or emotional calibration.

## What I Learned

Model evaluation is not just about picking the highest-scoring model. For product-facing LLM applications, the hard part is defining what "good" means for the user.

For this app, a good narrator needs to be accurate, clear, emotionally calibrated, and engaging without becoming clickbait. Generic scoring did not capture that well, so I moved toward pairwise comparison for style and source-grounded scoring for faithfulness.

The biggest lesson was that subjective quality can still be evaluated systematically if the task, rubric, inputs, and judge behavior are made explicit.
