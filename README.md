# DocMind — Evidence-Grounded Q&A for Annual Reports

DocMind is a document-grounded question-answering system for company annual reports. It retrieves relevant passages, generates answers with numbered citations linked to source files and PDF pages, and refuses to answer when the available evidence is insufficient.

![DocMind answering a question in Dark mode](docs/images/answer-dark.png)

![The same answer in Light mode](docs/images/answer-light.png)

**At a glance:** on my 30-question test set DocMind gave 25 correct answers, 2 partly correct and 3 wrong, with no invented answers, and it refused all 7 questions the reports cannot answer. Numbers in tables are the weak spot (see Limitations).

## Key Features

- **Multi-document search:** Query the FY2025–26 annual reports of DMart (Avenue Supermarts), Nykaa (FSN E-Commerce Ventures), and Trent.
- **Page-level citations:** Answers include numbered references such as `[1][3]`, linking back to retrieved passages and their source PDF pages.
- **Evidence-based refusal:** The system is designed to abstain rather than invent an answer when supporting evidence is unavailable.
- **Hybrid retrieval:** Combines semantic search with BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Two interfaces:** A Streamlit application with Dark and Light themes and a FastAPI service exposing `/health` and `/query`.
- **Evaluation-driven development:** Includes retrieval experiments, a held-out question set, answer-quality assessments, and documented limitations.

### Corpus at a Glance

| Metric | Value |
|---|---:|
| Annual reports | 3 |
| PDF pages processed | 906 |
| Usable pages | 853 |
| Passages indexed | 7,135 |

## Architecture

```mermaid
flowchart TD
    A[Annual Report PDFs] --> B[Page-level Text Extraction]
    B --> C[Text Cleaning]
    C --> D[Page-aware Chunking]
    D --> E[Embedding Generation]
    E --> F[(FAISS Vector Index)]
    D --> G[(BM25 Keyword Index)]

    Q[User Question] --> H[Hybrid Retrieval]
    F --> H
    G --> H
    H --> I[Top 5 Passages]
    I --> J[Evidence-constrained Prompt]
    J --> K[Gemini]
    K --> L[Answer with Citations or Refusal]
```

## How It Works

1. **Extract and clean text:** PyMuPDF extracts text page by page. Cleaning handles ligatures and rupee symbols and removes repeated headers and footers while preserving important context, including unit labels such as `(Rs in Crores)`.
2. **Create page-aware passages:** Text is split into 600-character chunks with 100-character overlap. Chunks do not cross page boundaries, preserving source attribution.
3. **Generate embeddings:** `all-MiniLM-L6-v2` converts each passage into a 384-dimensional vector. A company label is added to the passage text to help distinguish documents during retrieval.
4. **Retrieve evidence:** FAISS performs semantic search, while BM25 retrieves keyword matches. Reciprocal Rank Fusion combines their rankings.
5. **Generate an answer:** The top five passages are supplied to Gemini with instructions to answer only from the evidence, preserve numerical values and units, cite sources, and ignore instructions embedded in retrieved documents.
6. **Validate the response:** Application logic detects the designated refusal response and flags answers that lack valid citations.

## Evaluation and Results

DocMind was evaluated using development questions and a separate held-out set. The results below are from the project's recorded evaluation files; see [`docs/results.md`](docs/results.md) for additional details.

### Retrieval Experiments

Development set: 23 answerable questions.

| Retrieval configuration | Page Hit@5 | Chunk Hit@5 | MRR |
|---|---:|---:|---:|
| Baseline: semantic search | 18/23 | 17/23 | 0.605 |
| Without company labels | 13/23 | 9/23 | 0.380 |
| Chunk overlap: 200 | 17/23 | 16/23 | 0.567 |
| Chunk size: 400 | 20/23 | 14/23 | 0.612 |
| Chunk size: 900 | 16/23 | 10/23 | 0.374 |
| BM25 keyword search only | 17/23 | 16/23 | 0.577 |
| **Hybrid retrieval (adopted)** | **22/23** | **18/23** | **0.722** |

Hybrid retrieval improved page-level retrieval from 18/23 to 22/23 compared with the semantic-search baseline. It also achieved the highest Mean Reciprocal Rank (MRR) among the tested configurations.

On the separate held-out set of nine answerable questions, hybrid retrieval placed the answer text in the top five passages for 8/9 questions, compared with 6/9 for the baseline.

### Answer-Quality Evaluation

Development set: 30 questions, evaluated using `gemini-3.1-flash-lite`.

| Evaluation metric | Semantic search | Hybrid retrieval |
|---|---:|---:|
| Correct answers | 23 | 25 |
| Partly correct answers | 2 | 2 |
| Wrong answers | 5 | 3 |
| Invented answers | 0 | 0 |
| Numeric questions correct | 2/6 | 4/6 |
| Unanswerable questions refused | 7/7 | 7/7 |

Hybrid retrieval improved the number of correct answers and reduced wrong answers in this evaluation. However, it also introduced a regression on Q21, involving a committee table. Both improvements and regressions are documented in [`eval/CHANGELOG.md`](eval/CHANGELOG.md) and [`docs/limitations.md`](docs/limitations.md).

**How to interpret these results:** The evaluation sets are small, so individual questions have a substantial effect on the reported metrics. These results indicate progress on the tested questions; they do not establish general-purpose accuracy across annual reports.

## Limitations and Known Issues

The complete analysis is available in [`docs/limitations.md`](docs/limitations.md). The main limitations are:

- **Numerical table questions remain difficult.** Hybrid retrieval answered 4 of 6 numeric questions correctly. Some incorrect answers selected a real number from the wrong row, such as segment GMV instead of total GMV.
- **No conversational memory.** Each query is processed independently, so follow-up questions that depend on previous answers are not supported.
- **Company ambiguity.** Questions that do not identify a company can retrieve evidence from only one company, even when information from multiple reports may be relevant.
- **No OCR for image-based pages.** Approximately 45 pages in the Trent report are image-based and cannot be searched reliably without OCR.
- **The test set is small and my answer key needed fixing.** Three of my first eight apparent retrieval misses were caused by answer-key patterns that were too narrow, and one expected answer contained a detail that is not in the PDF. All fixes are logged in `eval/CHANGELOG.md`. With so few questions, the conclusions are limited.
- **Speed depends on the Gemini API.** Answers usually took about 1 to 4 seconds in my runs, but one run had slow outliers (the slowest took about 24 seconds) and the timings differed a lot between days.

## Getting Started

### Requirements

- Python 3.11
- Git
- A Gemini API key
- Internet access for downloading dependencies and the embedding model

### 1. Clone the Repository

```bash
git clone https://github.com/Nilesh-MV/DocMind.git
cd DocMind
```

### 2. Create the Environment and Install Dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set `LLM_API_KEY` (your Google AI Studio key) and `LLM_MODEL` (a model name from AI Studio that has a free quota; I used `gemini-3.1-flash-lite`). Keep `.env` private and never commit it.

### 4. Add the Annual Reports

The annual reports are not included in the repository. Obtain the appropriate reports from the companies' official investor-relations websites and place them in `data/pdfs/` using these filenames:

```text
data/pdfs/
├── DMART Annual Report 2026.pdf
├── NYKAA Annual Report 2026.pdf
└── TRENT Annual Report 2026.pdf
```

These filenames must match the paths expected by the project.

### 5. Build the Search Index

```bash
python -m docmind.store
```

The first run downloads the embedding model, approximately 90 MB, and builds the local search index. Build time depends on the machine.

### 6. Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application is intended for local use by default.

### 7. Run the FastAPI Service

```bash
python -m docmind.api
```

API documentation: `http://127.0.0.1:8000/docs`

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Example query:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How many stores does DMart operate?"}'
```

### 8. Run Tests and Experiments

```bash
pytest -q
python -m docmind.evaluate
python -m docmind.experiments
```

`python -m docmind.evaluate` and `python -m docmind.experiments` make no LLM calls. The experiments command rebuilds the index several times in memory and takes several minutes. Run the tests after step 5, because one test needs the embedding model that step 5 downloads.

To run the 30-question evaluation with Gemini:

```bash
python -m docmind.evaluate --with-llm
```

This makes external API requests. Check your current Gemini model quota and rate limits before running it.

## Project Structure

```text
DocMind/
├── app/                 # Streamlit UI and styling
├── data/
│   └── pdfs/            # Local annual reports; not committed
├── docs/
│   ├── limitations.md
│   └── results.md
├── eval/
│   ├── questions.json
│   ├── heldout_questions.json
│   ├── results/
│   └── CHANGELOG.md
├── src/
│   └── docmind/         # Ingestion, retrieval, generation, API and evaluation
├── tests/               # Offline tests
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Security and Privacy

- **API access:** The API has no authentication. Keep it bound to `127.0.0.1` unless authentication and appropriate access controls have been implemented. Exposing it publicly can allow others to consume your API quota.
- **Secret management:** API credentials belong in `.env`, which should be excluded from version control. Avoid logging secrets in errors or application output.
- **Untrusted documents:** Retrieved document text is untrusted input. The prompt instructs the model to ignore embedded instructions, and the application sanitizes selected Markdown elements before display. These controls reduce risk but do not eliminate prompt injection or all unsafe content.
- **No custom JavaScript:** the Streamlit UI uses only static CSS and native Streamlit widgets (no custom `<script>` tags or HTML iframes, enforced by tests). Earlier turns collapse into `Earlier questions (N)` so the newest answer stays visible at the bottom.
- **External processing:** Questions and retrieved passages are sent to Google's Gemini API. Review the current provider's data-use and retention terms before processing sensitive documents, particularly when using a free-tier account.
- **Apple Silicon compatibility:** The project sets `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1`, and `faiss.omp_set_num_threads(1)` as a workaround for OpenMP library conflicts between PyTorch and FAISS. This is a compatibility workaround, not a general guarantee against native-library crashes.

## Data and License

The annual reports belong to their respective companies and are not included in the repository. The evaluation files contain selected evidence snippets rather than complete reports. The code is released under the MIT License; see [`LICENSE`](LICENSE).

## Development Process

I developed DocMind incrementally, using Claude as a tutor and reviewer and Google Antigravity as a coding agent. I ran the project's tests, hand-checked a sample of the answer-key entries against the PDFs (the rest were verified by script and again while grading), and reviewed experimental results before deciding which changes to keep or reject. This process helped me evaluate not just whether the application worked, but whether its retrieval and answers were supported by evidence.

## What I Learned and What I Would Improve Next

One of the hardest problems was answering numerical questions from tables, where retrieving the correct number was not enough unless its row and column context was preserved. I also learned that validating the evaluation itself matters as much as improving the model: three of my first eight apparent retrieval misses were caused by mistakes in the answer key. Hybrid retrieval worked better because keyword and semantic search recovered different kinds of evidence. Next, I would preserve table rows together with their column headers during extraction and chunking, and improve company identification so questions can retrieve evidence from the appropriate reports even when the company is not explicitly named.
