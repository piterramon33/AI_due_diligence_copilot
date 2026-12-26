# Company routing: eval vs. main (BM25 + table context on)

Change: when a question names a company that is in the index ("What were Apple's total net sales?"),
`HybridRetriever` searches only that company's chunks. Company names come from the chunks' `company`
metadata, with legal suffixes dropped ("NVIDIA Corporation" -> "nvidia"), and must appear as whole words.
A question naming several companies is searched once per company and the results are interleaved by rank.
If the caller already filters by company, routing stays off. If the routed search finds nothing within the
caller's filters, it falls back to the normal search. `RetrievalConfig(route_companies=False)` turns it off.

Why: every 10-K shares most of a question's words ("total net sales", "fiscal 2026"), so the first-stage
retrievers often returned another company's table. Before, the top chunk was from the right filing for 90%
of questions; now 100%.

Setup as on 2026-12-24: 55 questions (52 scored), 4 10-Ks, 1,175 chunks, bge-small + bge-reranker-base on CPU.
"Before" is `eval/results/2026-12-24-bm25/`.

| Run | MRR | Recall@5 | Recall@10 | All evidence@10 | Right filing @1 | No evidence @10 |
|---|---|---|---|---|---|---|
| Full pipeline | 0.491 -> 0.521 | 0.644 -> 0.663 | 0.740 -> **0.788** | 0.692 -> 0.750 | 0.90 -> 1.00 | 11 -> 9 |
| Hybrid, no reranker | 0.478 -> 0.474 | 0.535 -> 0.516 | 0.708 -> 0.744 | 0.673 -> 0.692 | 0.96 -> 1.00 | 13 -> 11 |

The full pipeline now matches the run where search is limited to the question's filing by hand
(recall@10 0.788), so routing recovers all of that gap automatically.
Recall@10 gained on aapl-09, msft-05 (0 -> all evidence) and msft-01 (half -> all), and dropped on none.
At recall@5, aapl-09, msft-09 and nvda-13 gained; msft-02 (rank 4 -> 6) and nvda-10 (5 -> 6) slipped just past 5.
Table lookups: recall@10 0.70 -> 0.80; recall@5 0.57 -> 0.50 (that is msft-02).
Cost: about 0.5 s more per question (10.1 -> 10.6 s), and one extra search per extra company named.

## Tried, not shipped: a bigger rerank pool and blending reranker with first-stage ranks

The reranker sometimes pushes a correct table chunk down (nvda-03, nvda-08, tsla-01, cross-01). With routing on,
offline sweeps over the same cached candidates gave:

| Rerank pool | Blend weight on fused rank | Recall@5 | Recall@10 |
|---|---|---|---|
| 30 (current) | 0 | 0.663 | 0.788 |
| 40 | 0 | 0.663 | 0.808 |
| 40 | 0.5 | 0.625 | 0.827 |
| 30 | 1.0 | 0.644 | 0.779 |

Each step is one or two questions out of 52 and recall@5 drops with blending, so it is not clear it would hold
on new questions. A pool of 40 also costs a third more reranker time on CPU. Both are left out.

## What still misses

Comparison questions (cross-01..03) stay at recall@10 0.17: each needs three to five numbers from different
filings, and one generic question per company doesn't reach all of them. Splitting a comparison into one
sub-question per company and metric is the next step. msft-08 is a parsing loss (its cash-flow row is not in any chunk).
