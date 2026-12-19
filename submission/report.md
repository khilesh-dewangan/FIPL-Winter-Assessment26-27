---
candidate_name: "khilesh kumar dewangan"
github_repo: "https://github.com/khilesh-dewangan/FIPL-Winter-Assessment26-27"
llm_models: [gemini-3.5-flash-lite]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "none"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "TF-IDF + cosine similarity, top 5 results"                 # one line, e.g. "BM25 + vector search, top 5"
storage: [storage: ["JSON files"]]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: []          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0012  # must equal the value in metrics.json
p95_latency_seconds: 0.0      # 95% of tickets complete within this many seconds
---



# Report

## 1. Summary


## 2. Architecture

```mermaid
flowchart LR
  A[New ticket]  B[...]
```

## 3. How it decides


## 4. Finding the right sources


## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| | | | |

## 6. Results

| Metric | Value on practice_tickets |
|---|---:|
| solvability_accuracy | 0.85 |
| clarity_f1 | 0.40 |
| technical_routing_f1 | 1.00 |
| citation_hit_rate | 1.00 |
| avg_cost_usd_per_ticket | 0.0012 |



## 7. Limitations and next steps

