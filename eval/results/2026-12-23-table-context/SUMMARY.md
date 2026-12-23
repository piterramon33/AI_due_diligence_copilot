# Table context in table chunks: eval vs. the 2026-12-23 baseline

Change: each table chunk now starts with a line such as
`Table: Apple Inc. 10-K | Item 7. Management's Discussion ... | The following table shows net sales by reportable segment for 2026, 2025 and 2024 (dollars in millions):`
That line holds the company, the form, the section and up to 40 words of the paragraph before the table.
Turn it off with `DDC_TABLE_CONTEXT=0`. The setup matches the baseline: same 55 questions, 4 10-Ks, 1,175 chunks, bge-small + bge-reranker-base on CPU.
The baseline is in PR #9 (`eval/results/2026-12-23/`).

| Run | MRR | Recall@5 | Recall@10 | All evidence@10 |
|---|---|---|---|---|
| Full pipeline | 0.410 -> 0.443 | 0.442 -> **0.538** | 0.577 -> **0.663** | 0.519 -> 0.615 |
| Full pipeline, question's filing only | 0.474 -> 0.512 | 0.519 -> 0.663 | 0.663 -> **0.788** | 0.596 -> 0.750 |
| Hybrid, no reranker | 0.356 -> 0.383 | 0.439 -> 0.449 | 0.535 -> 0.641 | 0.462 -> 0.558 |
| Vector only | 0.333 -> 0.330 | 0.394 -> 0.413 | 0.494 -> 0.583 | 0.423 -> 0.519 |
| Keyword only | 0.228 -> 0.222 | 0.304 -> 0.304 | 0.381 -> 0.381 | 0.327 -> 0.327 |

Full pipeline, table_lookup recall@5: 0.17 -> 0.40. With the filing filter it goes from 0.17 to 0.57.
Explanation goes from 0.88 to 1.0. Lookup and risk are unchanged at 0.67. Calculation drops from 0.25 to 0.125 (one question of 4).

The vector side and the reranker get the gain. Keyword-only is unchanged: Postgres `ts_rank_cd` with OR'd query
terms still ranks dense prose chunks above tables. Chunking ceiling is unchanged at 72/73.
Questions with no evidence in the top 10 drop from 19 to 15. aapl-05, nvda-07 and nvda-08 now succeed, and so does one more.
