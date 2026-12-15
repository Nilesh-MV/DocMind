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

## To fill in after Step 8 (with real numbers)

### 8. Numeric questions are missed more often
TODO: add numbers, such as "found X of Y numeric questions in the top 5".

### 9. DocMind says "not found" when the answer exists
TODO: add numbers.

### 10. Answers can be incomplete when no company is named
TODO: add numbers.

### 11. Some answers are slow
TODO: add median and p95 latency.
