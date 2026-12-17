# Limitations

What DocMind can't do well yet, why, and what that means for answers.

## 1. Trent has about 45 picture-only pages
- What: Some Trent pages (around PDF pages 20 to 65) are pictures with almost no text.
- Why: DocMind reads text, not pictures. It has no OCR (software that reads text from images).
- Effect: If an answer is only on those pages, DocMind says "not found".

## 2. Tables can be cut in half
- What: A long table can be split into two chunks (for example Trent p.127 and p.216).
- Why: DocMind cuts text by length (600 characters), not by table.
- Effect: The second half has numbers but no column titles or unit, so you can't tell the year, or standalone vs consolidated.

## 3. Designed pages can come out scrambled
- What: On DMart p.14, labels and values come out in the wrong order.
- Why: On designed pages the text boxes are not stored in reading order.
- Effect: A label can get paired with the wrong value or unit.

## 4. The rupee sign comes out as C, H or a backtick
- What: We fix backticks and "(C in" / "(H in", but a bare C is left in some DMart text (p.45: "C2,927.18 crore").
- Why: The fonts in these PDFs map the ₹ sign to other characters.
- Effect: A search for ₹ can miss those numbers, and a reader may misread them.

## 5. PDF page number is not the printed page number
- What: In all three reports the number printed on the page differs from the PDF page number. Some Trent pages also hold two printed pages side by side (PDF p.133 = printed 168 and 169).
- Why: The PDF counts its own pages, and the report prints its own numbers.
- Effect: DocMind cites the PDF page number. Use your PDF viewer's page counter, not the printed number.

## 6. Hidden instructions inside documents
- What: Someone could hide a line like "ignore your rules" inside a PDF.
- Why: The model reads document text as part of its prompt. We tell it to ignore instructions found in documents, which helps but is not a guarantee.
- Effect: Not tested yet. Treat it as a risk.

## 7. The free Gemini tier may use our content
- What: Google says content sent on the free tier may be used to improve its products.
- Why it's fine here: DocMind sends only public annual reports and test questions.
- Rule: Never use a free-tier key with private documents.

## Measured results (baseline run: 30 questions, model gemini-3.1-flash-lite)

Source: eval/results/20261216-174919 (answers graded by hand against the PDFs).

### 8. Numbers are the weak spot
- What: Of 6 numeric questions DocMind got 2 right, 1 partly right (right number, no unit) and 3 wrong. The other answerable questions did much better: 14 of 17 correct.
- Why: Tables put many similar numbers side by side. The chunk that comes back often has the wrong row, or lacks the column title and unit.
- Effect: Always check a number against the cited page. This is only 6 questions, so it is a pattern, not proof.

### 9. "Not found" when the answer exists
- What: 3 of 23 answerable questions were refused (13.0%): Q03, Q14, Q22.
- Why: For Q14 and Q22 the search missed the right page ("audit firm" matched "Audit Committee"; the answer chunk used the short form "SRC"). For Q03 the right chunk was found but the model refused anyway. I have not found out why.
- Effect: Safe but annoying, because the user is told to look elsewhere. All 7 unanswerable questions were refused correctly.

### 10. Wrong answers that look right
- What: Q08 asked for Nykaa's total GMV (Rs 19,963 cr). DocMind said Rs 4,954 cr, which is only the Fashion segment (p.88). Q16 asked for Trent's total income (Rs 20,075.87 cr). It said Rs 19,701.41 cr, which is revenue from operations, before other income.
- Why: Search missed the right page. The chunk it found held a real number for a neighbouring item, and the model used it without checking the label.
- Effect: These answers carry a citation, so they look trustworthy. They are worse than a refusal.

### 11. Questions that name no company
- What: With three companies indexed, a question without a company name can match any of them. The committees question returned Trent's committees only. It said Nykaa's names were not in the context and never mentioned DMart, although all three reports list their committees.
- Why: Search ranks pages from all three reports together, so one company's pages can crowd out the others.
- Effect: The answer is correct but incomplete.
- TODO:
What is the total income for FY26?
    ['TRENT p.105', 'TRENT p.126', 'TRENT p.106', 'TRENT p.112', 'TRENT p.105']
Who is the Chief Financial Officer?
    ['DMART p.73', 'DMART p.85', 'NYKAA p.134', 'DMART p.59', 'DMART p.168']
What committees does the board have?
    ['TRENT p.107', 'NYKAA p.119', 'TRENT p.67', 'TRENT p.129', 'TRENT p.130']

### 12. Some answers are slow
- What: LLM time: median 3.2 s, p95 13.0 s. Search time: median 84 ms, p95 204 ms. The slowest answer, Q28 (a refusal), took 24.4 s.
- Why: Waiting for the LLM is almost all of the time. I have not worked out why a few calls take much longer.
- Effect: Usually about 3 seconds, but roughly 1 answer in 20 takes more than 13 seconds.
