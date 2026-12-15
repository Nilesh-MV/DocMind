# Limitations

## Image-only pages (Trent)

- What happens: Trent PDF pages about 20 to 65 (a brand section) have no extractable text, and 45 pages were dropped by the minimum-length rule.
- Why: Extraction cannot read images, and OCR is not used.
- Effect on answers: Questions answerable only on those pages will be refused and cannot be cited.

## Tables split mid-way, column headers lost

- What happens: A table can be cut across two chunks, such as the Trent summary financial table on p.127 and the Trent cash flow on p.216.
- Why: Chunks are cut by length within each page, so the second chunk loses the column headers (which year, standalone or consolidated) and the unit line.
- Effect on answers: Numbers become ambiguous.

## Infographic pages with jumbled reading order

- What happens: On DMart p.14, a label such as "REVENUE PER RETAIL BUSINESS AREA SQ FT" appears next to the wrong unit or value.
- Why: Text boxes on the page are extracted in the wrong order.
- Effect on answers: Answers using that page can pair a label with the wrong unit or value.

## Rupee sign extracted as C, H or a backtick

- What happens: Cleaning converts backticks to the rupee sign and fixes "(C in" and "(H in" unit patterns, but a bare "C" remains in some DMart prose (p.45 has "C2,927.18 crore").
- Why: The rupee symbol is extracted as C, H, or a backtick depending on the font.
- Effect on answers: A search for the rupee sign misses the bare "C", and a reader could misread it.

## Two-page spreads

- What happens: Nykaa and Trent have wide pages, and Trent PDF p.133 holds printed pages 168 and 169, so the printed page number differs from the PDF page number.
- Why: Chunks never cross a PDF page, and citations use the PDF page number.
- Effect on answers: Users must use their PDF viewer's page number to locate cited pages.

## Prompt injection reduced, not solved

- What happens: Protection against instructions inside retrieved text relies on prompt rules and has not been tested.
- Why: The prompt tells the model to treat document text as untrusted and ignore instructions inside it, which reduces but does not remove the risk.
- Effect on answers: Instructions inside document text could still affect answers.

## Free tier may use content to improve Google's products

- What happens: This project sends only public annual reports and test questions.
- Why: Google's pricing page says free-tier content may be used to improve its products.
- Effect on answers: Do not use a free-tier key with private documents.

## Dense search misses numeric questions

TODO after Step 8: fill with measured numbers.

## False refusals when retrieval misses

TODO after Step 8: fill with measured numbers.

## Incomplete answers when no company is named

TODO after Step 8: fill with measured numbers.

## LLM latency spikes

TODO after Step 8: fill with measured numbers.
