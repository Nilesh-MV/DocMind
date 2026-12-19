# Evaluation set changelog

## v2 (after error analysis of the first baseline run)

The first baseline used an answer key built from one search pattern per question. Reading what was actually retrieved showed that for 5 questions the answer was also present, in different wording, on other pages. Only the answer key was changed (never DocMind). Each change was checked by reading the PDF text.

- **Q02**: The same fact is also on p15 and p45 in different wording ('added 85 new stores'). The first key only matched p9.
- **Q14**: The auditor name is also written 'S.R. Batliboi' (no space) on more pages. Pattern widened; still a real miss.
- **Q15**: The name is also written in 'name then title' order (e.g. p129, p74). The first key only matched 'title then name' on p368.
- **Q18**: p116 also says 'We ended the year with 1,286 stores across 321 cities' (lowercase 'stores'). The first key was case-sensitive and missed it.
- **Q23**: Deloitte is named as statutory auditor on several pages (p6, p109 and the audit report). The first key only accepted the p262 contact list.

Questions that stay real misses after the correction: Q08, Q14, Q16, Q18, Q22 (checked against the PDFs).

Rule for future edits: only widen the key when the retrieved text really answers the question, and record the reason here.

## v3 (after grading the first LLM run)

- **Q11**: the expected answer contained a claim that is not in the PDF ('has not declared one since incorporation'). It was removed. Page 103 only says the Board has not recommended any dividend for the year. The evidence pages did not change, so retrieval numbers are unaffected, and the grade for Q11 is unchanged.

Rule: every detail in an expected answer must be found in the PDF text before it is kept.

## Known issue (found while grading the hybrid LLM run)

- **Q21**: the evidence pattern does not match the committee table on p110, which is written as "1. Mr. Noel N. Tata Chairman Non-Independent Non-Executive 5 5". The dense run answered Q21 correctly from that chunk, yet the chunk metric counted it as a miss. The chunk-hit numbers therefore undercount the baseline slightly. The graded end-to-end answers are the authoritative result. The pattern was NOT changed after seeing results.
