# BM25 keyword ranking: eval vs. main (table context on)

Change: `PgSearchStore.keyword_search` now ranks with BM25 (k1 1.2, b 0.75), computed in SQL, in place of
Postgres `ts_rank_cd`. `ts_rank_cd` has no IDF. On long questions it favoured long prose chunks that repeat
common words ("fiscal", "2026", the company name) over short table chunks holding the rare term that
matters. Document frequencies come from the GIN index, with one count per query term. N and the average
chunk length are cached for 5 minutes. Only the 200 best chunks by `ts_rank` are BM25-scored: on this corpus,
pools of 50, 200 and all chunks gave the same results. `keyword_ranking="ts_rank_cd"` restores the old behaviour.
Queries that use search syntax (quotes, -exclude, OR) keep the old ranking.

The setup is the same as the 2026-12-23 runs: 55 questions, 4 10-Ks, 1,175 chunks with table context,
bge-small + bge-reranker-base on CPU. The "before" numbers are from `eval/results/2026-12-23-table-context/`.

| Run | MRR | Recall@5 | Recall@10 | All evidence@10 | Table lookup r@5 |
|---|---|---|---|---|---|
| Full pipeline | 0.443 -> 0.491 | 0.538 -> **0.644** | 0.663 -> **0.740** | 0.615 -> 0.692 | 0.40 -> 0.57 |
| Full pipeline, question's filing only | 0.512 -> 0.534 | 0.663 -> 0.663 | 0.788 -> 0.788 | 0.750 -> 0.750 | 0.57 -> 0.50 |
| Hybrid, no reranker | 0.383 -> 0.478 | 0.449 -> 0.535 | 0.641 -> 0.708 | 0.558 -> 0.673 | 0.23 -> 0.33 |
| Keyword only | 0.222 -> 0.427 | 0.304 -> 0.545 | 0.381 -> 0.612 | 0.327 -> 0.538 | 0.10 -> 0.30 |

Full pipeline, recall@5 by type: table_lookup 0.40 -> 0.57, calculation 0.13 -> 0.38, lookup 0.67 -> 0.78.
Explanation, risk, comparison and false_premise are unchanged.
Questions with no evidence in the top 10 drop from 15 to 11. Six start succeeding (aapl-01, aapl-03, msft-02, tsla-02,
tsla-10, tsla-12), and two stop (aapl-09, nvda-08).

With search limited to the question's filing, nothing changes overall. Common words already have little weight
inside a single filing, so BM25's IDF mostly helps when searching across companies.

Cost: keyword search takes about 0.05 s per question, up from 0.02 s. The full pipeline is still dominated by the CPU reranker (about 9-10 s).
