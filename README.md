# Policy RAG

An employee policy assistant that answers with a verbatim excerpt from an active policy and its source ID. If the retrieved excerpts cannot answer the question, the assistant can abstain. Archived policies stay out of the index, so a superseded deadline never appears as a current citation.

The project benchmarks retrieval and answer quality separately. [Read the results](RESULTS.md).

## Quick start

The keyword baseline runs offline with Python 3.10+ and SQLite FTS5. It reports Recall@3, MRR@3, and median query time.

```bash
python3 rag.py benchmark
python3 -m unittest -v
```

With [Ollama](https://docs.ollama.com/) running locally, pull the models and try one answerable question and one question outside the corpus:

```bash
ollama pull embeddinggemma
ollama pull qwen2.5:3b
python3 rag.py ask "How long do I have to submit a business expense?" --ollama
python3 rag.py ask "When do public-library books become overdue?" --ollama
```

The expense example returns **“Submit business expenses within 30 calendar days of the transaction.”** with source ID `expenses-current`. The library example returns `{"answer": null, "citations": []}`.

## How it works

1. Index active passages only. The lexical baseline uses SQLite BM25. The model-backed benchmark also compares dense embeddings, hybrid ranking via reciprocal rank fusion, and an LLM reranker.
2. Give the local model numbered, contiguous excerpts from the top passages. It selects an excerpt or returns zero to abstain.
3. Validate the response against the available choices and copy the selected text directly from the corpus. An invalid choice abstains. Use `--answer-mode free-text` to compare the same retriever with a model-written answer.

## Reproduce the comparison

```bash
python3 rag.py benchmark --ollama
audit_dir=$(mktemp -d)
for mode in evidence free-text; do
  python3 rag.py audit --ollama --cases fixtures/heldout.json \
    --answer-mode "$mode" > "$audit_dir/$mode.jsonl"
  python3 score_answers.py "$audit_dir/$mode.jsonl" --details
done
```

The corpus contains fictional policies, including an archived version. The 24 held-out questions cover supported requests, paraphrases, and unsupported requests. The scorer checks retrieved sources, verbatim evidence, and labeled facts. These checks are specific to the fixture and answer correctness can still require human review.

[Ollama embedding API](https://docs.ollama.com/api/embed) · [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
