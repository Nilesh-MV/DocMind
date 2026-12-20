# Results

DocMind answers questions over three FY2025-26 annual reports (DMart, Nykaa, Trent: about 900 PDF pages). Every number below comes from files in eval/results/.

## 1. How I tested

- 30 dev questions (23 answerable, 7 that should be refused), answers checked against the PDFs.
- 11 held-out questions (9 answerable, 2 to refuse) written later, run once.
- Measures: page hit@5 (right page in the top 5), chunk hit@5 (the answer text is in a top-5 chunk), MRR (how high the right result ranks).
- With 23 questions, one question is about 4 points, so small differences are noise.

## 2. Retrieval experiments (dev set, 23 answerable)

| Setting | Chunks | Page hit@5 | Page hit@10 | Page MRR | Chunk hit@5 |
|---|---|---|---|---|---|
| Baseline (600 chars, overlap 100, company label) | 7,135 | 18/23 | 21/23 | 0.605 | 17/23 |
| No company label | 7,135 | 13/23 | 17/23 | 0.380 | 9/23 |
| Overlap 200 | 8,605 | 17/23 | 19/23 | 0.567 | 16/23 |
| Chunks of 400 | 11,785 | 20/23 | 22/23 | 0.612 | 14/23 |
| Chunks of 900 | 4,552 | 16/23 | 19/23 | 0.374 | 10/23 |
| Keywords only (BM25) | 7,135 | 17/23 | 21/23 | 0.577 | 16/23 |
| **Hybrid (keywords + meaning, rank fusion)** | 7,135 | **22/23** | 22/23 | **0.722** | **18/23** |

## 3. Held-out check (9 answerable questions)

| | Page hit@5 | Chunk hit@5 | Page MRR | Chunk MRR |
|---|---|---|---|---|
| Baseline | 8/9 | 6/9 | 0.633 | 0.499 |
| Hybrid | 9/9 | 8/9 | 0.711 | 0.661 |

## 4. Graded answers (all 30 dev questions, model gemini-3.1-flash-lite)

| | Dense only | Hybrid |
|---|---|---|
| Correct / partial / wrong / hallucinated (of 30) | 23 / 2 / 5 / 0 | 25 / 2 / 3 / 0 |
| Answerable questions correct (of 23) | 16 | 18 |
| Numeric questions correct (of 6) | 2 | 4 |
| False refusals (answer existed) | 3 (13.0%) | 2 (8.7%) |
| Unanswerable correctly refused | 7/7 | 7/7 |

## 5. What I decided

- Kept: 600-character chunks, overlap 100, company label before embedding.
- Rejected: overlap 200, chunks of 400 (right page more often but the answer text less often), chunks of 900.
- Adopted: hybrid search. It fixed Q14, Q16 and Q22, helped Q17 partly by luck, and cost one regression (Q21).

## 6. Speed

- Search: about 60 to 85 ms.
- LLM: median 3.2 s (p95 13.0 s) on 16 Dec, but median 0.7 s (p95 1.0 s) on 19 Dec. The model is the same, so the difference comes from the API on the day, not from hybrid search.

## 7. In my own words

**What I built.** DocMind answers questions about three company annual reports (DMart, Nykaa and Trent, about 900 PDF pages). It finds the most relevant passages, gives them to an AI model, and shows the answer with the file and page it came from. If the reports do not contain the answer, it says "I could not find this" instead of guessing. On my 30 test questions it refused all 7 questions it should refuse, and none of its answers was invented.

**What surprised me most.** The hard part was not the AI model, it was the search. Numbers were the worst. When I asked for Nykaa's total GMV, it answered with Fashion's GMV (Rs 4,954 cr instead of Rs 19,963 cr), because the search brought back a nearby number and the model used it. The second surprise: 3 of my first 8 "misses" were mistakes in my own answer key, not in DocMind. Checking the test was as important as improving the system.

**What still fails.** Of 30 questions: 25 correct, 2 partly correct, 3 wrong, 0 invented. The 3 wrong ones are Q03 (it refused although the answer was in the report), Q08 (the Fashion versus total GMV mix-up) and Q21 (hybrid search broke an answer that worked before). Tables are the weak spot, because a table can be cut in two and the numbers lose their column title and unit. With only 30 questions, all these numbers are rough.

**What I would do next.** First, fix tables: keep each table row together with its column titles and unit, since that is behind most of my wrong answers. Second, handle questions that do not name a company, such as "What is the total income?", by searching each company. Then finish the API and the Streamlit page. I would add OCR later, but it only helps Trent's picture pages, and none of my wrong answers came from there.
