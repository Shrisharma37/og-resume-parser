# Niyukti Real-World Resume Parser Evaluation Benchmark (Phase 1)

> [!IMPORTANT]
> **Benchmark Separation Policy**: The `synthetic/` benchmark validates the evaluation pipeline and parser regression handling across formats and layouts. **Do not present synthetic benchmark scores as real-world parser accuracy.** True real-world accuracy must be measured separately using 15–20 manually verified, anonymized or consented real resumes in `real_anonymized/`.

---

## 1. Directory Structure

```text
benchmark/
├── README.md                                  # Instructions, privacy rules, OCR setup
├── ground_truth.schema.json                   # JSON Schema for manually verified expected outputs
├── resumes/
│   ├── synthetic/                             # 10 synthetic PDF / DOCX / scanned-PDF fixtures (tracked)
│   │   ├── pdf/
│   │   ├── docx/
│   │   └── scanned_pdf/
│   └── real_anonymized/                       # 15–20 real anonymized/consented resumes (GITIGNORED)
├── ground_truth/
│   ├── synthetic/                             # Manually authored synthetic ground-truth JSONs (tracked)
│   └── real_anonymized/                       # Manually verified real ground-truth JSONs (GITIGNORED)
└── reports/
    ├── synthetic_evaluation_report_local_fast.{md,json}
    └── synthetic_evaluation_report_hybrid_accurate.{md,json}
    # Any real_* reports written here are GITIGNORED
```

---

## 2. Tesseract OCR Setup (Required for Scanned PDFs & Images)

The evaluation runner **never skips scanned PDFs** when OCR is unavailable. Instead, it separates `ocr_unavailable` outcomes from `ocr_succeeded` and `genuine_parsing_failures` so OCR gaps stay transparent.

### Installation
- **Windows:**
  ```powershell
  winget install UB-Mannheim.TesseractOCR
  ```
  Ensure `C:\Program Files\Tesseract-OCR\tesseract.exe` exists, or set:
  ```powershell
  $env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt-get update && sudo apt-get install -y tesseract-ocr
  ```
- **macOS (Homebrew):**
  ```bash
  brew install tesseract
  ```

### Verify Detection
```powershell
.venv\Scripts\python -c "from src.extractors.image_extractor import find_tesseract_binary; print(find_tesseract_binary())"
```

---

## 3. Adding Real Anonymized Resumes (15–20 Target Set)

All files placed under `benchmark/resumes/real_anonymized/` and `benchmark/ground_truth/real_anonymized/`, as well as `benchmark/reports/real_*`, are excluded from Git via `.gitignore`.

### Step 1: Privacy & Anonymization Checklist
Before saving any real resume under `benchmark/resumes/real_anonymized/`:
1. Replace real candidate name with a synthetic placeholder (unless explicit written consent allows retention offline).
2. Replace real email address with `@example.com` / `@example.org`.
3. Replace real phone number with a synthetic sequential dummy number (`+91 9000000xxx` or `+1-555-01xx`) while preserving the original formatting style (spaces, dashes, country code).
4. Replace personal LinkedIn/GitHub URLs with synthetic handles while preserving URL structure (e.g., with/without `https://`).
5. Strip embedded PDF metadata/hyperlinks if they contain identifying links or tokens.

### Step 2: Author Manually Verified Ground Truth
> [!CAUTION]
> **Never generate ground truth by running the parser or an LLM and copying its output.** Every ground-truth JSON must be verified manually by reading the resume document directly.

1. Create `benchmark/ground_truth/real_anonymized/<sample_id>.json` matching `benchmark/ground_truth.schema.json`.
2. Explicitly set `"is_synthetic": false`, `"verified_by": "<reviewer>"`, and `"verified_at": "YYYY-MM-DD"`.
3. For any field or section omitted in the resume, set `null` or `[]` and list it in `"expected_absent_fields"`. The evaluator never counts missing data as an extraction success.
4. Separate `"technical_skills"` from `"non_technical_skills"`, and list aspirational, negated, title-only, or hedged mentions in `"forbidden_skills"`.
5. Validate schema conformance before running evaluation:
   ```powershell
   .venv\Scripts\python scripts/run_real_world_eval.py --split real_anonymized --validate-only
   ```

---

## 4. Running Evaluations

`LOCAL_FAST` and `HYBRID_ACCURATE` are **always evaluated and reported separately** so deterministic behavior and AI-assisted repair behavior are never conflated.

### Synthetic Framework Validation Benchmark
```powershell
# Generate / refresh synthetic files and ground truths
.venv\Scripts\python scripts/generate_synthetic_benchmark.py

# Run LOCAL_FAST and HYBRID_ACCURATE into separate reports
.venv\Scripts\python scripts/run_real_world_eval.py --split synthetic --mode both
```

### Real Anonymized Benchmark
```powershell
# Run real evaluation with PII redaction enabled automatically in reports/logs
.venv\Scripts\python scripts/run_real_world_eval.py --split real_anonymized --mode LOCAL_FAST --out-prefix real_evaluation_report
.venv\Scripts\python scripts/run_real_world_eval.py --split real_anonymized --mode HYBRID_ACCURATE --out-prefix real_evaluation_report
```
