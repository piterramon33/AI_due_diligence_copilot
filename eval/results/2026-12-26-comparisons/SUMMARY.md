# Comparison questions: sub-questions per company + abbreviation expansion

Two changes in `HybridRetriever`, both on by default:

1. **Sub-questions per company** (`focus_subqueries`). A question that lists several companies ("Compare
   Apple's and NVIDIA's fiscal 2026 R&D spending") was already searched once per company (PR 16). Each search
   now uses the question rewritten for that company ("NVIDIA's fiscal 2026 R&D spending"), so the reranker
   scores the company's own figure instead of looking for a passage that compares companies. Names that are not
   a plain list ("NVIDIA's revenue from Microsoft") leave the question unchanged.
2. **Abbreviations spelled out** (`expand_abbreviations`, `app/retrieval/query.py`). 10-K tables write
   "Research and development", while people ask about "R&D". The full form is appended to the question
   (R&D, SG&A, capex, PP&E, opex, COGS, EPS, FCF, RPO, YoY, ...).

Setup as on 2026-12-25: 52 scored questions, 4 10-Ks, bge-small + bge-reranker-base on CPU.
"Before" is main with company routing (PR 16), re-run on this machine: recall@10 0.788, the same as on 2026-12-25.

| Run | MRR | Recall@5 | Recall@10 | All evidence@10 | Comparison r@10 | No evidence @10 |
|---|---|---|---|---|---|---|
| Before (PR 16) | 0.521 | 0.663 | 0.788 | 0.750 | 0.17 | 9 |
| Abbreviations only | 0.579 | 0.721 | 0.846 | 0.808 | 0.50 | 6 |
| Both (shipped) | 0.584 | **0.740** | **0.856** | 0.827 | 0.50 | 6 |

Most of the gain comes from spelling out abbreviations: aapl-07, nvda-11, nvda-12 and cross-02 all ask about
"R&D" and now find the "Research and development" rows. Rewriting sub-questions per company adds a little on top
(cross-02's two figures move from ranks 7 and 4 to 3 and 2). No question loses evidence at recall@5 or @10.
A first version expanded "capex" to "capital expenditures purchases of property and equipment", which pushed
tsla-07's prose sentence out of the top 10. "capital expenditures" alone fixed it.

By type, recall@10: table_lookup 0.80 -> 0.90, lookup 0.89 -> 0.94, comparison 0.17 -> 0.50.

## Still missing

- cross-01 ("Which of Apple, NVIDIA and Tesla had the highest revenue growth?") finds none of its three
  figures. The rewritten question ("NVIDIA had the highest revenue growth in their latest fiscal year?") still
  doesn't name the metric the way the filings do ("Revenue for fiscal year 2026 was ... up 65%").
- cross-03: Apple's net income row is not in Apple's top 5.
- msft-08 is a parsing loss (its cash-flow row is in no chunk).
