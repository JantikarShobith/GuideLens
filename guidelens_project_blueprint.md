# GuideLens: Automated PRISMA 2020 Reporting Checker
**Complete Engineering Blueprint & AI Code-Generation Specification**

---

## 1. Project Overview (For Team & AI Builder)
- **Project Title:** GuideLens: Automated PRISMA 2020 Reporting Checker for Systematic Reviews and Meta-Analyses
- **Institution:** B.M.S. College of Engineering (BMSCE), Bengaluru — Department of CSE (5th Semester Mini Project)
- **Team:** Sharan (`1BM24CS367`), Shobith (`1BM24CS351`), Charu Chandra (`1WN24CS071`), Anish Nagpal (`1WN24CS040`)
- **Guide:** Manasa M, Assistant Professor, Dept. of CSE
- **Domain & SDG:** AI & Natural Language Processing | Primary: **SDG 9 (Target 9.5)**, Secondary: **SDG 3**
- **Core Goal:** Build a modular web application where a user uploads a systematic review / meta-analysis PDF and receives an item-by-item **PRISMA 2020** compliance audit (27 items / 42 sub-items) with verified evidence quotes, color-coded PDF highlights, and a side-by-side comparison against a plain LLM.
- **Core Engineering Contribution (What Makes GuideLens Different from ChatGPT):**
  1. **Deterministic Python Code Verifier (Not LLM-verifying-LLM):** After the LLM Judge picks an evidence quote, Python code verifies that the quote actually exists in the PDF text and contains all mandatory PRISMA sub-elements, downgrading vague wording (e.g., *"a comprehensive search was conducted"*) to `Partly Reported`.
  2. **Built-in Abstention (`Check Manually`):** When the LLM Judge and Python Verifier disagree, the system refuses to guess and flags the item for human review.
  3. **4-State Verdicts:** `Reported`, `Partly Reported`, `Not Reported`, `Check Manually` (plus `Not Applicable` for meta-analysis-only items if the paper has no statistical pooling).
  4. **Omission-Focused Evaluation:** Explicitly evaluates **Recall on `Not Reported` items** across 4 progressive versions (V1 Plain LLM → V4 Full GuideLens).

---

## 2. Strict Scope: What IS Included vs. What IS Excluded

### ✅ INCLUDED (Must Be Built)
1. **Full PRISMA 2020 Checklist (`prisma_2020.json`):** All 27 items (42 sub-items) stored externally as JSON with required sub-elements, target sections, and vague-phrase lists.
2. **Modular 6-Step Backend Pipeline (FastAPI):**
   - Step 1: PDF text & section parsing with exact page numbers (`PyMuPDF`).
   - Step 2: Rule-based fast checks for deterministic items (title keywords, registration IDs like PROSPERO/OSF, flow diagram mention).
   - Step 3: Local vector embeddings & section-aware retrieval (`sentence-transformers` `all-MiniLM-L6-v2`).
   - Step 4: LLM Judge using free-tier cloud API (**Google Gemini API** primary, **Groq API** fallback) returning strict JSON (verdict, verbatim quote, page, missing details).
   - Step 5: Deterministic Python Code Verifier (fuzzy substring existence check + mandatory sub-element check + vague-phrase downgrade + `Check Manually` disagreement flag).
   - Step 6: Color-coded PDF highlighter (`PyMuPDF`) generating an annotated PDF (`Green` = Reported, `Yellow` = Partly Reported, `Blue` = Check Manually).
3. **Multi-Page Streamlit Frontend:**
   - **Page 1 — PRISMA 2020 Audit (Split-Screen):** PDF upload, "Run PRISMA 2020 Check" button, summary metric cards, CSV/JSON export, **Left Panel** (27 expandable items showing verdict, quote, missing details, and PRISMA requirement), **Right Panel** (color-coded highlighted PDF viewer).
   - **Page 2 — Plain LLM vs. GuideLens Compare Mode:** Side-by-side dashboard running V1 (Plain LLM) vs. V4 (Full GuideLens) on the same uploaded PDF.
4. **4-Version Evaluation Harness (`evaluation/`):**
   - Automated scripts to run V1, V2, V3, and V4 on **15–20 papers** (Option A: 10–15 sampled from Kataoka et al.'s public benchmark if accessible + 5 team-labelled papers including `A_Systematic_Review_and_Meta-Analysis_of_Intelligent_Irrigation_Systems.pdf`), scalable to all 108 papers (Option B) via a CLI flag.
   - Computes Precision, Recall, F1, Cohen's Kappa, and **Recall on `Not Reported` items** using `scikit-learn`.

### ❌ EXCLUDED (Do NOT Build — Keep as Future Work)
- Other reporting guidelines: **CONSORT, SPIRIT, STROBE, TRIPOD, PRIOR** (only keep the JSON schema extensible for them).
- Paid-only APIs (OpenAI GPT-4o, Anthropic Claude API).
- Second LLM-as-Verifier calls (Verifier must be 100% deterministic Python code).
- OCR for scanned/image-only PDFs (assume text-selectable academic PDFs).
- User authentication, login pages, or cloud databases (local file storage / session state is sufficient).
- Fake or hardcoded evaluation metrics (all numbers in the report must come from real runs).

---

## 3. Locked-In Tech Stack

| Layer | Technology / Library | Plain-Language Purpose (For Viva) |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core programming language for both backend and frontend. |
| **Backend API** | `FastAPI` + `Uvicorn` | Runs the 6-step analysis pipeline and exposes REST API endpoints (`/analyze`, `/compare`). |
| **Frontend UI** | `Streamlit` + `streamlit-pdf-viewer` | Builds the 2-page interactive website and displays the highlighted PDF side-by-side. |
| **PDF Parsing & Highlighting** | `PyMuPDF` (`fitz`) | Extracts text page-by-page, detects sections, and draws colored highlight boxes on verified quotes. |
| **Local Retrieval (RAG)** | `sentence-transformers` (`all-MiniLM-L6-v2`) + `numpy` | Converts paragraphs and PRISMA questions into vectors to find the most relevant paragraphs locally (free, fast). |
| **LLM Judge** | `google-genai` (Gemini API free tier) + `groq` (fallback) | Reads retrieved paragraphs and outputs a structured JSON verdict + verbatim quote. |
| **Deterministic Verifier** | Python `re`, `difflib` / `rapidfuzz` | Checks if the LLM's quote really exists in the PDF and contains every required detail. |
| **Evaluation Metrics** | `scikit-learn`, `pandas` | Calculates Accuracy, Precision, Recall, F1, Cohen's Kappa, and `Not Reported` Recall. |

---

## 4. Strict Modular Folder Structure (1 File = 1 Pipeline Step)

> **Instructions for AI Code Generator (Antigravity):**
> You MUST follow this exact file structure. Do NOT dump all logic into one big file. Each step of the pipeline must live in its own clean, well-commented Python module so a student can open any file and explain that exact step in a viva.

```text
guidelens/
├── .env.example                     # API key template (GEMINI_API_KEY, GROQ_API_KEY)
├── requirements.txt                 # All Python dependencies
├── README.md                        # Setup and run instructions
│
├── config/
│   └── prisma_2020.json             # All 27 PRISMA items (42 sub-items), required elements, vague phrases
│
├── backend/
│   ├── main.py                      # FastAPI server exposing /analyze, /compare, and /health
│   ├── models.py                    # Pydantic data schemas for requests, verdicts, and reports
│   ├── pipeline.py                  # Master orchestrator that calls Steps 1 → 6 in sequence
│   │
│   ├── step1_pdf_parser.py          # STEP 1: PyMuPDF text extraction, page tracking & section splitting
│   ├── step2_rule_checker.py        # STEP 2: Regex/rule checks for easy items (Title, Registry, Flow Diagram)
│   ├── step3_retriever.py           # STEP 3: Local embeddings (all-MiniLM-L6-v2) & top-k paragraph retrieval
│   ├── step4_llm_judge.py           # STEP 4: Gemini/Groq API call returning strict JSON verdict + quote
│   ├── step5_verifier.py            # STEP 5: Deterministic Python Verifier (quote check + sub-elements + Check Manually)
│   └── step6_pdf_highlighter.py     # STEP 6: PyMuPDF highlighter drawing Green/Yellow/Blue boxes on the PDF
│
├── frontend/
│   ├── app.py                       # Streamlit entry point & navigation config
│   ├── pages/
│   │   ├── 1_PRISMA_Audit.py        # Page 1: Split-screen UI (Left: 27 items, Right: Highlighted PDF) + CSV/JSON export
│   │   └── 2_Compare_Mode.py        # Page 2: Side-by-side Plain LLM (V1) vs. GuideLens (V4) comparison
│   └── components/
│       └── item_card.py             # Reusable UI card for displaying a single PRISMA item & its expandable details
│
└── evaluation/
    ├── run_ablation.py              # Runs V1, V2, V3, V4 on a folder of PDFs (supports --limit 20 or --limit 108)
    ├── compute_metrics.py           # Computes Precision, Recall, F1, Kappa & Not-Reported Recall via scikit-learn
    └── sample_ground_truth.csv      # Template CSV for human-labelled ground truth
```

---

## 5. Data Schemas

### 5.1 `config/prisma_2020.json` (Item Schema)
Each of the 27 PRISMA items (and sub-items like `24a`, `24b`) must follow this structure:
```json
{
  "id": "6",
  "section": "Methods",
  "topic": "Information sources",
  "requirement": "Specify all databases, registers, websites, organisations, reference lists and other sources searched or consulted to identify studies. Specify the date when each source was last searched or consulted.",
  "target_sections": ["Methods", "Search Strategy", "Data Sources"],
  "check_type": "llm_plus_verifier",
  "required_elements": [
    {
      "name": "database_names",
      "patterns": ["pubmed", "medline", "embase", "scopus", "web of science", "cochrane", "ieee", "sciencedirect", "google scholar", "cinahl", "psycinfo"]
    },
    {
      "name": "search_date",
      "patterns": ["\\b(19|20)\\d{2}\\b", "january|february|march|april|may|june|july|august|september|october|november|december", "up to", "through", "until"]
    }
  ],
  "vague_phrases": [
    "a comprehensive search was conducted",
    "relevant databases were searched",
    "literature was searched systematically"
  ]
}
```

### 5.2 Per-Item Audit Output Schema (`backend/models.py`)
```json
{
  "item_id": "6",
  "topic": "Information sources",
  "requirement": "Specify all databases...",
  "judge_verdict": "Reported",
  "final_verdict": "Partly Reported",
  "evidence_quote": "A comprehensive search was conducted across IEEE Xplore and Scopus.",
  "page_number": 3,
  "quote_verified_in_pdf": true,
  "missing_details": ["search_date"],
  "verifier_reason": "Database names found, but exact search date is missing. Downgraded to Partly Reported."
}
```

---

## 6. Deterministic Verifier Logic (`step5_verifier.py`)

This is the core logic that must be implemented in pure Python (zero LLM calls):
1. **If `judge_verdict == "Not Reported"` or `"Not Applicable"`:** Keep verdict as-is.
2. **Quote Existence Check:** Normalize whitespace/punctuation and run fuzzy substring matching (`rapidfuzz.fuzz.partial_ratio >= 85`) of `evidence_quote` against the full PDF text.
   - If the quote does **NOT** exist in the PDF → override `final_verdict = "Check Manually"` and log `"Hallucinated or unverified quote"`.
3. **Vague-Wording & Required-Elements Check:**
   - Check if `evidence_quote` (plus its immediate surrounding sentence) matches every regex/keyword group in `required_elements`.
   - If the quote matches a `vague_phrases` pattern OR is missing one or more `required_elements`:
     - If `judge_verdict == "Reported"` → downgrade to **`"Partly Reported"`** (or **`"Check Manually"`** if 0 required elements are found, indicating strong Judge/Verifier disagreement).
4. **Pass:** If the quote exists in the PDF and satisfies all required elements → keep `final_verdict = "Reported"`.

---

## 7. Color-Coding Standard (`step6_pdf_highlighter.py` & UI)
- 🟢 **Green (`#28a745`):** `Reported` (Verified quote + all required details present)
- 🟡 **Yellow (`#ffc107`):** `Partly Reported` (Quote exists, but vague or missing sub-details)
- 🔴 **Red (`#dc3545`):** `Not Reported` (No highlight in PDF; flagged in left panel)
- 🔵 **Blue (`#007bff`):** `Check Manually` (Judge and Verifier disagreed; needs human check)
- ⚪ **Gray (`#6c757d`):** `Not Applicable` (e.g., meta-analysis statistical item in a non-meta-analysis review)

---

## 8. 4-Version Evaluation Protocol (`evaluation/run_ablation.py`)
The evaluation script must support running 4 distinct modes on the same PDFs:
- **V1 (Plain LLM):** Sends the full PDF text with a simple prompt (*"Check this paper against PRISMA 2020"*). No checklist JSON, no retrieval, no verifier.
- **V2 (Checklist Prompt):** Sends the full PDF text + the 27-item PRISMA 2020 checklist prompt.
- **V3 (Checklist + RAG + Quotes):** Uses Steps 1, 3, and 4 (section parsing + local embeddings retrieval + LLM Judge with quotes), **without** Step 5 (Verifier).
- **V4 (Full GuideLens):** Uses all Steps 1–5 (Rules + Retrieval + LLM Judge + Deterministic Verifier + `Check Manually` flag).

**Metrics to Output (`compute_metrics.py`):**
- Overall Accuracy, Macro Precision, Macro Recall, Macro F1, Cohen's Kappa ($\kappa$).
- **Headline Metric:** Recall on `Not Reported` items (directly proves whether GuideLens reduces LLM over-generosity).
- For V4: Percentage of items sent to `Check Manually` + accuracy on the remaining automatically answered items.

---

## 9. Plain-Language Viva Cheat Sheet (How to Explain Your Code)

If your professor asks *"How does your website work under the hood?"*, walk them through this exact flow:
1. **Frontend (`frontend/pages/1_PRISMA_Audit.py`):** The user uploads a PDF in the Streamlit web app and clicks **Run PRISMA 2020 Check**. Streamlit sends the PDF file via an HTTP `POST` request to our FastAPI backend.
2. **Backend Entry (`backend/main.py` & `pipeline.py`):** FastAPI receives the PDF and runs our 6 modular Python files in order:
   - `step1_pdf_parser.py` uses **PyMuPDF** to read the PDF and split it into pages and sections.
   - `step2_rule_checker.py` uses fast Python rules to check obvious items (like whether "systematic review" is in the title or if a PROSPERO ID exists).
   - `step3_retriever.py` uses **Sentence-Transformers** locally to find the top 3–5 paragraphs relevant to each PRISMA item.
   - `step4_llm_judge.py` sends only those relevant paragraphs to the **Gemini API** and asks for a verdict and an exact quote.
   - `step5_verifier.py` is **our main contribution**: pure Python code checks that the quote actually exists in the PDF and contains every required detail. If it's vague, it downgrades it to `Partly Reported`; if the LLM and code disagree, it flags `Check Manually`.
   - `step6_pdf_highlighter.py` uses **PyMuPDF** to highlight the verified quotes directly on the PDF in Green, Yellow, or Blue.
3. **Result Display:** FastAPI sends back the JSON report + the highlighted PDF. Streamlit displays the 27 items on the left and the highlighted PDF on the right.
4. **Compare Mode (`frontend/pages/2_Compare_Mode.py`):** Runs V1 (Plain LLM) and V4 (Full GuideLens) side-by-side so you can visually see the plain LLM over-rating missing items while GuideLens catches them.