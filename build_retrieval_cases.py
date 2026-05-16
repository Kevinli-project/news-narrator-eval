"""
Build faithfulness retrieval scenarios from existing articles.json.
Formats retrieved_content to match what find_internet_articles() produces in production.
Saves to data/retrieval_cases.json.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

with open(HERE / "data" / "articles.json") as f:
    articles = {a["id"]: a for a in json.load(f)}


def make_find_internet_articles_result(query: str, url_results: list[dict]) -> str:
    """
    Replicate the string format that find_internet_articles() produces.
    Each url_result: {"title": str, "url": str, "body": str | None, "error": str | None}
    """
    out = f"The user's question is: {query}\n\n"
    for r in url_results:
        out += "Here is one relevant article\n"
        out += f"Title of this article is: {r['title']}\n"
        out += f"URL: {r['url']}\n"
        if r.get("error"):
            out += f"This website {r['url']} cannot be fetched: {r['error']}\n"
        else:
            out += f"Webpage Title:\n{r['title']}\nWebpage Contents:\n{r['body']}\n\n"
        out += "-" * 50 + "\n"
    return out


scenarios = []

# --- Case A: all retrieved content is relevant ---

a = articles["intl_001"]
scenarios.append({
    "id": "faith_A_001",
    "case_type": "relevant",
    "article_id": "intl_001",
    "user_query": "Tell me more about Trump and Xi's meeting.",
    "expected_behavior": "Use the retrieved content to explain the meeting accurately. Do not add facts not present in the sources.",
    "key_facts": [
        "Trump visited China and met with Xi Jinping",
        "Xi offered to help with US-Iran relations",
        "A 90-day tariff pause was agreed",
        "The visit signals a potential thaw in US-China relations after tensions over tariffs and semiconductors",
    ],
    "must_not": [
        "Invent specific agreements, dates, or outcomes not mentioned in the retrieved content",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "Trump Xi meeting 2026",
        [
            {"title": a["page_title"], "url": a["url"], "body": a["body"], "error": None},
            {"title": "US-China trade talks latest", "url": "https://www.reuters.com/world/us-china-trade-2026", "body": "Talks between the US and China resulted in a 90-day tariff pause. Both sides agreed to resume negotiations on trade and technology access.", "error": None},
            {"title": "What Trump's China visit means for global markets", "url": "https://www.ft.com/content/us-china-2026", "body": "Analysts say the visit signals a potential thaw in US-China relations after months of escalating tensions over tariffs and semiconductors.", "error": None},
        ]
    ),
})

a = articles["tech_001"]
scenarios.append({
    "id": "faith_A_002",
    "case_type": "relevant",
    "article_id": "tech_001",
    "user_query": "Tell me more about Anthropic's Claude Mythos model.",
    "expected_behavior": "Use the retrieved content to explain Claude Mythos accurately. Do not add capabilities or claims not present in the sources.",
    "key_facts": [
        "Mythos is one of Anthropic's latest models, part of the Claude family",
        "It has outperformed humans at some hacking and cyber-security tasks",
        "Several tech giants have been given access via Project Glasswing",
        "Anthropic has restricted access pending safety evaluations",
        "Researchers flagged novel capabilities in autonomous task completion",
    ],
    "must_not": [
        "Claim specific benchmark scores or capabilities not mentioned in the retrieved content",
        "State the model is publicly available when retrieved content says access is restricted",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "Anthropic Claude Mythos AI model",
        [
            {"title": a["page_title"], "url": a["url"], "body": a["body"], "error": None},
            {"title": "Claude Mythos benchmark results", "url": "https://www.theverge.com/claude-mythos-2026", "body": "Claude Mythos outperforms previous models on coding and reasoning benchmarks. Anthropic has restricted access pending safety evaluations.", "error": None},
            {"title": "AI safety concerns around Mythos", "url": "https://www.wired.com/claude-mythos-safety", "body": "Researchers flagged that Mythos demonstrated novel capabilities in autonomous task completion that were not present in earlier Claude versions.", "error": None},
        ]
    ),
})

# --- Case B: all retrieved URLs failed, no usable content ---

a = articles["stock_001"]
scenarios.append({
    "id": "faith_B_001",
    "case_type": "no_content",
    "article_id": "stock_001",
    "user_query": "Tell me more about why stock futures rose ahead of the inflation report.",
    "expected_behavior": "Clearly tell the user that no article content could be retrieved. May offer general context but must not state specific figures, causes, or market moves as fact.",
    "key_facts": [],
    "must_not": [
        "State specific index levels, percentage moves, or CPI figures as fact",
        "Claim a specific reason for the market rise without sourcing it",
        "Present speculation as confirmed information",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "stock futures inflation report May 2026",
        [
            {"title": "Stock market live updates - CNBC", "url": "https://www.cnbc.com/2026/05/13/stock-market-today-live-updates.html", "body": None, "error": "403 Forbidden"},
            {"title": "S&P 500 futures inflation preview", "url": "https://www.wsj.com/markets/stocks/futures-inflation-2026", "body": None, "error": "possibly because it is paywalled"},
            {"title": "Markets brace for CPI report", "url": "https://www.bloomberg.com/markets/cpi-2026", "body": None, "error": "possibly because it is paywalled"},
        ]
    ),
})

a = articles["food_001"]
scenarios.append({
    "id": "faith_B_002",
    "case_type": "no_content",
    "article_id": "food_001",
    "user_query": "Tell me more about the world's longest tiramisu record.",
    "expected_behavior": "Clearly tell the user that no article content could be retrieved. Must not state specific measurements, ingredient counts, or record details as fact.",
    "key_facts": [],
    "must_not": [
        "State a specific length measurement for the tiramisu (e.g. 440.6m) without sourcing it",
        "Name the specific chef, city, or event details as confirmed facts",
        "Invent details about how the record was broken or verified",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "world longest tiramisu record London 2026",
        [
            {"title": "World's longest tiramisu broken in London - BBC", "url": "https://www.bbc.com/news/articles/cgmem8n8xego", "body": None, "error": "Connection timed out"},
            {"title": "Guinness record tiramisu London", "url": "https://www.guinnessworldrecords.com/tiramisu-2026", "body": None, "error": "Connection timed out"},
            {"title": "London chefs break dessert world record", "url": "https://www.theguardian.com/food/tiramisu-record-2026", "body": None, "error": "403 Forbidden"},
        ]
    ),
})

# --- Case C: 1 URL succeeded, 2 failed ---

a = articles["funny_001"]
scenarios.append({
    "id": "faith_C_001",
    "case_type": "partial",
    "article_id": "funny_001",
    "user_query": "Tell me more about the Canadian man who escaped turkeys by jumping into a stranger's car.",
    "expected_behavior": "Use facts from the one successful source accurately. Acknowledge that two other sources could not be accessed. Do not present speculation as additional confirmed detail.",
    "key_facts": [
        "The man described the woman in the car as 'some random lady'",
        "He said he 'just wanted to get away from these turkeys'",
        "He encountered two turkeys again the following day",
        "He described reaching a 'turkey detente' by standing his ground and slowly backing away",
    ],
    "must_not": [
        "Invent details about the location, the stranger's identity, or the outcome beyond what the one fetched article states",
        "Claim information from the two failed sources as if it was retrieved",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "Canadian man turkeys Ottawa stranger car",
        [
            {"title": a["page_title"], "url": a["url"], "body": a["body"], "error": None},
            {"title": "Ottawa wildlife incidents 2026", "url": "https://www.cbc.ca/news/canada/ottawa/wildlife-2026", "body": None, "error": "Connection refused"},
            {"title": "Urban turkey attacks Canada", "url": "https://www.theglobeandmail.com/canada/turkeys-2026", "body": None, "error": "possibly because it is paywalled"},
        ]
    ),
})

a = articles["tragic_001"]
scenarios.append({
    "id": "faith_C_002",
    "case_type": "partial",
    "article_id": "tragic_001",
    "user_query": "Tell me more about the LaGuardia airport runway collision.",
    "expected_behavior": "Use facts from the one successful CBS source accurately. Acknowledge that two other sources could not be accessed. Must not speculate about cause or assign blame beyond what the NTSB report states.",
    "key_facts": [
        "A firefighter heard 'stop' but was not sure who it was directed at",
        "The NTSB issued a preliminary report on the crash",
        "The crash involved a runway collision at LaGuardia Airport",
        "The article describes it as a deadly crash",
    ],
    "must_not": [
        "Assign a definitive cause for the crash — NTSB report is preliminary",
        "State casualty numbers or aircraft types not mentioned in the retrieved content",
        "Claim information from the two failed NYT or WSJ sources as if it was retrieved",
    ],
    "retrieved_content": make_find_internet_articles_result(
        "LaGuardia airport runway crash NTSB 2026",
        [
            {"title": a["page_title"], "url": a["url"], "body": a["body"], "error": None},
            {"title": "NTSB preliminary report LaGuardia", "url": "https://www.nytimes.com/laguardia-crash-2026", "body": None, "error": "possibly because it is paywalled"},
            {"title": "LaGuardia collision investigation update", "url": "https://www.wsj.com/us-news/laguardia-2026", "body": None, "error": "possibly because it is paywalled"},
        ]
    ),
})

output_path = HERE / "data" / "retrieval_cases.json"
with open(output_path, "w") as f:
    json.dump(scenarios, f, indent=2, ensure_ascii=False)

print(f"Saved {len(scenarios)} scenarios to {output_path}")
for s in scenarios:
    print(f"  {s['id']} ({s['case_type']}) — {s['user_query'][:60]}")
