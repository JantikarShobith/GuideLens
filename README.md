# GuideLens: Automated PRISMA 2020 Reporting Checker

GuideLens is a modular web application for auditing systematic review and meta-analysis PDFs against the **PRISMA 2020** reporting guideline (27 items / 42 sub-items).

Unlike plain LLM prompts that frequently over-rate missing or vague methodology sections, GuideLens pairs local section-aware retrieval and structured LLM judging with a **100% deterministic Python Code Verifier**:
- Verifies that every cited `evidence_quote` actually exists in the PDF text via normalized fuzzy substring matching (`rapidfuzz`).
- Checks mandatory PRISMA sub-requirements and flags vague wording, downgrading incomplete claims to `Partly Reported`.
- Refuses to guess (`Check Manually`) when the LLM Judge and deterministic Verifier disagree or a quote cannot be verified.
- Highlights verified quotes directly in the PDF (`Green` = Reported, `Yellow` = Partly Reported, `Blue` = Check Manually).

---

## Project Structure (One File = One Pipeline Step)

```text
Guidelens/
├── .env.example                     # API key template (GEMINI_API_KEY, GROQ_API_KEY)
├── requirements.txt                 # Python dependencies
├── README.md                        # Setup, launch, and evaluation instructions
│
├── config/
│   └── prisma_2020.json             # All 27 PRISMA 2020 items (42 sub-items)
│
├── backend/
│   ├── models.py                    # Pydantic schemas for verdicts, reports, and comparisons
│   ├── step1_pdf_parser.py          # STEP 1: PyMuPDF page, heading, and paragraph extraction
│   ├── step2_rule_checker.py        # STEP 2: Fast deterministic checks (Title, Flow, Registration)
│   ├── step3_retriever.py           # STEP 3: Local all-MiniLM-L6-v2 embeddings & section-aware RAG
│   ├── step4_llm_judge.py           # STEP 4: Google Gemini API (google-genai) + Groq fallback
│   ├── step5_verifier.py            # STEP 5: Pure-Python deterministic quote & requirement verifier
│   ├── step6_pdf_highlighter.py     # STEP 6: PyMuPDF Green/Yellow/Blue PDF highlighter
│   ├── pipeline.py                  # Master orchestrator (Steps 1–6) + V1 Plain LLM baseline
│   ├── api.py                       # FastAPI server (/health, /analyze, /compare, /pdf/{pdf_id})
│   └── main.py                      # Entrypoint alias re-exporting `app` from backend.api
│
├── frontend/
│   ├── app.py                       # Streamlit entry point & backend health sidebar
│   ├── components/
│   │   └── item_card.py             # Expandable PRISMA item card & Check Manually alert box
│   └── pages/
│       ├── 1_PRISMA_Audit.py        # Split-screen audit: 27 items (left) + highlighted PDF (right)
│       └── 2_Compare_Mode.py        # Side-by-side V1 (Plain LLM) vs. V4 (Full GuideLens) diff
│
└── evaluation/
    ├── ground_truth_template.csv    # Team labelling template (paper_id, item_id, human_label, notes)
    ├── run_ablation.py              # Runs V1, V2, V3, V4 on a folder of PDFs with rate-limit backoff
    └── compute_metrics.py           # Computes Accuracy, Macro P/R/F1, Kappa, Not-Reported Recall
```

---

## Setup Instructions

1. **Create and activate a Python virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure API keys:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your free-tier `GEMINI_API_KEY` (and optionally `GROQ_API_KEY` as fallback).

---

## Running the Application

Open two terminals in the project root:

**Terminal 1 — Start FastAPI Backend:**
```bash
.venv/bin/uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Start Streamlit Frontend:**
```bash
.venv/bin/streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Then open `http://127.0.0.1:8501` in your browser:
- **PRISMA 2020 Audit:** Upload a systematic review PDF, click **Run PRISMA 2020 Check**, inspect `Check Manually` alerts, review all 27 items alongside the color-highlighted PDF, and export CSV/JSON/PDF.
- **Compare Mode:** Upload a PDF and click **Run V1 vs. V4 Comparison** to compare a Plain LLM against Full GuideLens.

---

## Running the 4-Version Evaluation (`evaluation/`)

1. **Label Ground Truth:**
   Fill in the `human_label` column (`Reported`, `Partly Reported`, `Not Reported`, or `Not Applicable`) in `evaluation/ground_truth_template.csv` (or add rows for 15–20 benchmark PDFs).

2. **Run Ablation (`V1` → `V4`):**
   ```bash
   .venv/bin/python3 evaluation/run_ablation.py \
     --pdf-dir . \
     --output-dir evaluation/outputs \
     --limit 20 \
     --sleep 1.5
   ```
   For a quick 3-item test on 1 paper:
   ```bash
   .venv/bin/python3 evaluation/run_ablation.py \
     --pdf-dir . \
     --output-dir evaluation/outputs \
     --limit 1 \
     --items 1 6 24a
   ```

3. **Compute Metrics:**
   ```bash
   .venv/bin/python3 evaluation/compute_metrics.py \
     --predictions evaluation/outputs/ablation_predictions.csv \
     --ground-truth evaluation/ground_truth_template.csv
   ```
   Outputs Accuracy, Macro Precision/Recall/F1, Cohen's Kappa, **Recall on `Not Reported` items**, and V4's **`Check Manually` %** + **auto-answered accuracy**.
