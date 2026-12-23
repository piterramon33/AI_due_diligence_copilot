# 10-K retrieval eval: first real run (2026-12-23)

Eval set v1.1: 55 questions (52 scored, 3 unanswerable skipped) over the Apple FY2026, Microsoft FY2026,
NVIDIA FY2026 and Tesla FY2025 10-Ks, fetched from EDGAR. Ingested with `app.ingestion` defaults
(350 words, 50 overlap): 1,175 chunks, 279 of them tables. Real models: BAAI/bge-small-en-v1.5 and
BAAI/bge-reranker-base, CPU only. Top 10 kept per question.

| Run | MRR | Recall@5 | Recall@10 | All evidence@10 | Right filing@1 | s/question |
|---|---|---|---|---|---|---|
| Full pipeline (hybrid + rerank) | 0.410 | 0.442 | 0.577 | 0.519 | 0.923 | 9.3 |
| Full pipeline, search limited to the question's filing | 0.474 | 0.519 | 0.663 | 0.596 | 1.000 | 8.6 |
| Hybrid, no reranker | 0.356 | 0.439 | 0.535 | 0.462 | 0.904 | 0.20 |
| Vector only (bge-small) | 0.333 | 0.394 | 0.494 | 0.423 | 0.962 | 0.15 |
| Keyword only (Postgres full text) | 0.228 | 0.304 | 0.381 | 0.327 | 0.635 | 0.02 |

Chunking ceiling: 72 of 73 evidence spans exist in some chunk (98.6%). The lost one is msft-08
("Additions to property and equipment ..."), so nearly every miss is a ranking miss, not a chunking miss.

Full pipeline, recall@5 by question type: explanation 0.88, lookup 0.67, risk 0.67, calculation 0.25,
table_lookup 0.17, comparison 0.0, false_premise 0.0.

19 questions retrieve none of their evidence in the top 10: aapl-01, aapl-03, aapl-05, nvda-03, nvda-07,
nvda-08, nvda-11, nvda-12, tsla-01, tsla-02, tsla-10, tsla-12, msft-02, msft-05, msft-08, msft-12,
cross-01, cross-02, cross-03. Most are number lookups whose answer sits in a short table chunk
(about 500 characters) that carries no company name, year or caption, so neither search side matches it.

Notes: the reranker adds about 0.04 recall@10 at about 9 s per question on CPU. Each search side helps the other.
A run file named keyword-nofx-none-filter_doc in eval/runs/ came from synthetic filings in November and is not included.
