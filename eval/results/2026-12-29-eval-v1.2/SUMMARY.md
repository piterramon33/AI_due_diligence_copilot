# Eval v1.2: 12 more comparison questions

The eval set had only 3 comparison questions, too few to measure a fix for them without overfitting.
v1.2 adds cross-04 to cross-15, 12 questions that compare figures every 10-K reports: operating income,
net income, diluted EPS, operating cash flow, capex, gross margin, R&D, employees, buybacks, revenue growth
and cash. They cover every pair of companies, plus three-company and four-company questions.
Every evidence span was found word for word in the filing text and is covered by at least one stored chunk.
cross-15's answer has a hand-calculated decline, so it is `derived`.

Baseline on current main (PR 17: company routing, per-company sub-questions, abbreviation expansion),
bge-small + bge-reranker-base on CPU, top 10:

| Questions | Recall@5 | Recall@10 | All evidence@10 |
|---|---|---|---|
| All 64 scored | 0.704 | 0.814 | 0.766 |
| The 52 from v1.1 (unchanged) | 0.740 | 0.856 | 0.827 |
| 15 comparison questions | 0.539 | 0.606 | 0.467 |

Comparison questions, recall@10: 7 of 15 get all their evidence (cross-02, 05, 06, 07, 09, 10, 14).

Patterns in the misses, for the next fix:

- **"Which grew faster" questions fail completely** (cross-01, cross-13): no growth figure is found for any company.
  The rewritten sub-question ("NVIDIA grew revenue faster in fiscal 2026?") doesn't match how filings state growth.
- **Four companies in one question** (cross-11): with 10 results shared across four companies, each gets two or three
  slots, and only Apple's employee count makes it.
- **One company's figure missing out of two or three** (cross-03, 04, 12, 15): usually Microsoft's or Tesla's line is
  just outside its company's share of the top 10.
- **Capex** (cross-08): neither NVIDIA's "Purchases related to property and equipment" line nor Tesla's
  "Capital expenditures amounted to" sentence is found.
