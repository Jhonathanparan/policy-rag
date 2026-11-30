# Evaluation results

## Held-out answer comparison

Both modes ran on the same [frozen set of 24 synthetic questions](fixtures/heldout.json), including 16 answerable questions and eight outside the scope of the active corpus. Both runs used dense retrieval at top 3 with `embeddinggemma` and generation with `qwen2.5:3b` at temperature 0. Ollama 0.40.19 ran locally on an Apple M4. The frozen fixture has SHA-256 `c69c904f069dcf2cbc49a0e19b428485de2f6d049ec2a8e52557a22b21c78624`.

| Metric | Evidence selection | Free-text generation |
| --- | ---: | ---: |
| Expected source retrieved on answerable questions | 16/16 | 16/16 |
| Correct cited answers, automated rubric | 14/16 | 7/16 |
| Correct cited answers, manual review | 14/16 | 9/16 |
| Answerable questions declined | 2/16 | 7/16 |
| Unsupported questions correctly declined | 5/8 | 8/8 |
| Unsupported questions answered | 3/8 | 0/8 |
| Archived or unknown sources retrieved | 0/24 | 0/24 |
| Median query and answer latency | 2,295.57 ms | 2,127.31 ms |

Manual review checked every non-null answer against the question and its cited source. The free-text mode correctly answered two identity questions with `IT` and `Hosts`. The phrase rubric marked them incomplete because it expected an explicit supplying or escorting verb. The raw scorer output preserves that difference.

Evidence selection gave wider coverage on answerable questions. Free-text generation was more conservative on unsupported questions in this run. The evidence mode offered irrelevant excerpts from current policies for a question about the retired 2023 receipt policy, a visitor elevator question, and a question asking for an airport taxi spending cap. Verbatim sourcing preserves the policy text. Relevance still needs review. Use the evidence mode to demo and review source selection. Improve abstention on these near-miss questions before relying on it for live policy decisions.

Inspect the raw [evidence selection](results/evidence.jsonl) and [free-text generation](results/free-text.jsonl) runs. Score both without a model from this directory:

```bash
python3 score_answers.py results/evidence.jsonl --details
python3 score_answers.py results/free-text.jsonl --details
```

## Development retrieval benchmark

One local Ollama run on 15 answerable questions from the synthetic corpus. The runs used `embeddinggemma` for dense retrieval and `qwen2.5:3b` for reranking. Median latency measures a query after the passages have been indexed.

| Retrieval strategy | Recall@3 | MRR@3 | Median query time |
| --- | ---: | ---: | ---: |
| BM25 | 0.80 | 0.77 | 0.02 ms |
| Dense embeddings | 1.00 | 1.00 | 9.39 ms |
| Hybrid | 0.87 | 0.82 | 9.04 ms |
| Hybrid with LLM reranker | 1.00 | 1.00 | 1,386.91 ms |

On this fixture, dense retrieval and reranking both placed the labeled passage first on all 15 questions. The reranker took about 1.4 seconds per query, so dense retrieval is the default. BM25 stays available as the offline baseline. The result applies to the small synthetic corpus, and it should be rerun on the corpus and hardware a reviewer cares about.

## Earlier development answer audit

With dense retrieval and the same chat model, the audit produced four substantive cited answers across 15 answerable questions. Nine returned no answer, and two returned placeholders that the regression check now routes to review. Both unsupported questions returned no answer. This separates retrieval success from answer coverage and identifies generation as the next part to improve.
