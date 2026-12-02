# 📄 Niyukti Resume Intelligence Engine (v2.0)

An enterprise-grade, high-speed **Hybrid Resume Parsing & Candidate Intelligence Platform**. Ingests unstructured PDF, DOCX, and text resumes, performs two-column layout-aware reconstruction with selective per-page OCR fallback, resolves multi-resume candidate identities, and outputs strictly validated JSON conforming to Schema 2.0.

Built with Python 3.13, PyMuPDF, Pydantic v2, OpenAI (`gpt-4o-mini`), MongoDB, and Streamlit.

---

## ⚡ Architecture: The 6-Phase Multi-Stage Pipeline

Rather than passing monolithic multi-page documents to an LLM (which is slow, costly, and prone to hallucinations), Niyukti implements a **Deterministic-First, Selectively Repaired Architecture**:

```text
                           Uploaded Resume (.pdf / .docx / .txt)
                                             │
             [ Layout-Aware Reconstruction & Selective Per-Page OCR (<15ms) ]
             • Two-column spatial gutter & banner separation
             • Per-page raster/scan detection & OCR fallback
             • Embedded link extraction (PDF annotations & DOCX relationships)
                                             │
                                             ▼
                 [ Deterministic Block-First Parsers (<5ms) ]
                 • Section segmentation & canonical header mapping
                 • Profile & contact extraction (phone/date disambiguation)
                 • EducationBlock qualification association & typed CGPA/SGPA
                 • Skill evidence spans with calibrated confidence clamping
                 • Experience & project wrapped-bullet merging (no placeholders)
                                             │
                                             ▼
                        [ Repair Planner & Quality Gate ]
                        • Analyzes heuristic confidence & missingness
                        • If high-confidence -> Bypasses AI entirely (0ms, $0)
                        • If damaged/placeholder -> Generates bounded RepairTarget
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
         [ High-Confidence Path ]                       [ Selective AI Repair ]
             (Deterministic)                             • Bounded context (≤2000 chars)
                     │                                   • OpenAI structured JSON patch
                     │                                   • 7-Tier Validator (≥0.70 conf,
                     │                                     verbatim evidence overlap,
                     │                                     chronology sanity check)
                     │                                   • Atomic Patch Applier
                     │                                               │
                     └───────────────────────┬───────────────────────┘
                                             │
                                             ▼
                          [ Bidirectional Legacy Adapter ]
                          • CanonicalResume (rich internal domain model)
                          • ResumeOutput (Schema 2.0 MongoDB persistence contract)
                                             │
                                             ▼
                     [ Multi-Resume Candidate Entity Resolver ]
                     • Deterministic candidate_id hashing (email > phone > linkedin)
                     • Multi-resume skills union & career history consolidation
                     • Resumes collection (documents) vs. Candidates collection (people)
```

---

## 🚀 Key Technical Highlights

1. **Deterministic-First Speed**: Completes local parsing in **<15ms**; total hybrid repair in **~1.5s** (over 8x faster than pure LLM approaches).
2. **Zero Hallucination Guarantee**: Extracted entities are validated against verbatim source document text. Current benchmark hallucination rate: **0.00%**.
3. **Selective Per-Page OCR**: Analyzes text density page-by-page. Digital pages extract at native speeds, while image/scanned pages trigger selective OCR fallback.
4. **Candidate Entity Resolution**: Separates *resumes* (document uploads) from *candidates* (individual people). Multiple resume submissions over time automatically merge under a single `candidate_id` tracking `resume_ids` history, file hashes, and aggregated skills.
5. **Schema 2.0 & Backward Compatibility**: Bidirectional adapter (`LegacyResumeAdapter`) guarantees seamless round-trip conversion and zero regression for legacy database records.
6. **Production Migration & Audit CLI**: Safe migration script with `--dry-run` simulation mode to inspect upgrades before committing database changes.

---

## 📊 Benchmark Evaluation Metrics

Tested against the Niyukti golden benchmark evaluation set:

| Component | Metric | Score | Target |
| :--- | :--- | :---: | :---: |
| **Profile Extraction** | Exact / Token Accuracy | **100.0%** | $\ge 95\%$ |
| **Technical Skills** | Precision | **100.0%** | $\ge 90\%$ |
| **Technical Skills** | Recall | **83.3%** | $\ge 80\%$ |
| **Technical Skills** | F1 Score | **88.9%** | $\ge 85\%$ |
| **Education Segmentation** | Degree & Campus F1 | **100.0%** | $\ge 90\%$ |
| **Experience Extraction** | Company & Role F1 | **77.8%** | $\ge 75\%$ |
| **Projects Extraction** | Title & Stack F1 | **88.9%** | $\ge 80\%$ |
| **Hallucination Rate** | Verbatim Missingness | **0.00%** | $< 1.0\%$ |

---

## 📂 Repository Layout

```text
og-resume-parser/
├── scripts/
│   ├── evaluate_accuracy.py        # Benchmark accuracy & hallucination metrics CLI
│   └── migrate_v1_to_v2.py         # MongoDB Schema 2.0 & Candidates migration CLI
│
├── src/
│   ├── domain_models.py            # Canonical typed internal Pydantic models (Candidate, CanonicalResume)
│   ├── schemas.py                  # Schema 2.0 persistence contract (ResumeOutput, Metadata)
│   ├── database.py                 # MongoDB repository (resumes & candidates collections)
│   ├── candidate_resolver.py       # Deterministic candidate_id generation & resume merging
│   ├── orchestrator.py             # Pipeline controller (routing, timing, repair coordination)
│   │
│   ├── extractors/
│   │   ├── pdf_extractor.py        # PyMuPDF two-column parser & per-page selective OCR
│   │   └── docx_extractor.py       # DOCX sequential paragraph/table order extractor
│   │
│   ├── parsers/
│   │   ├── section_mapper.py       # Canonical section boundary segmentation
│   │   ├── education_parser.py     # Block-first education & grade inference
│   │   ├── skills_parser.py        # Evidence-based skill extraction & confidence clamping
│   │   ├── experience_parser.py    # Experience candidate extraction & wrapped-bullet merger
│   │   ├── projects_parser.py      # Project candidate extraction & title filtering
│   │   └── heuristic_parser.py     # Deterministic regex rules
│   │
│   ├── adapters/
│   │   └── legacy_resume_adapter.py # CanonicalResume <-> ResumeOutput bidirectional adapter
│   │
│   └── ai/
│       ├── repair_planner.py       # Bounded repair target identification
│       ├── openai_repair_client.py # Structured OpenAI repair API client
│       ├── gemini_repair_client.py # Backward-compatible shim -> openai_repair_client.py
│       ├── repair_validator.py     # 7-tier validation filter
│       └── patch_applier.py        # Atomic telemetry & patch application
│
├── tests/                          # 90+ comprehensive unit and integration tests
├── ui/
│   └── streamlit_app.py            # Interactive Streamlit dashboard
├── requirements.txt                # Python dependencies
└── pytest.ini                      # Test runner configuration
```

---

## 💻 CLI & Runbook Guide

### 1. Run the Streamlit Dashboard
```powershell
streamlit run ui/streamlit_app.py
```
Open `http://localhost:8501`. Drag and drop any `.pdf`, `.docx`, or `.txt` resume to view structured sections, confidence scores, and synchronized Candidate IDs.

### 2. Run the Accuracy & Hallucination Benchmark
```powershell
# Run benchmark summary
python scripts/evaluate_accuracy.py

# Run with detailed per-resume metrics breakdown
python scripts/evaluate_accuracy.py --detailed

# Export metrics report to JSON
python scripts/evaluate_accuracy.py --json-out benchmark_results.json
```

### 3. Run MongoDB Migration (v1 to Schema 2.0)
```powershell
# Step 1: Dry-run simulation (verifies documents with zero DB writes)
python scripts/migrate_v1_to_v2.py --dry-run

# Step 2: Apply migration to live database
python scripts/migrate_v1_to_v2.py --batch-size 100
```

### 4. Database Querying & Management CLI
```powershell
# Check MongoDB connection & collection counts
python src/database.py --status

# List recent candidate profiles
python src/database.py --list-candidates

# List recent parsed resumes
python src/database.py --list
```

### 5. Run the Test Suite
```powershell
# Run all unit, integration, and benchmark tests
pytest -v
```

---

## 📋 Schema 2.0 Output Structure

```json
{
  "profile": {
    "full_name": "Alex Mercer",
    "email": "alex.mercer@example.com",
    "phone": "+1-555-0199",
    "location": "San Francisco, CA",
    "linkedin_url": "https://linkedin.com/in/alexmercer",
    "github_url": "https://github.com/alexmercer",
    "portfolio_url": null,
    "summary": "Senior Backend Engineer with 5+ years of experience designing microservices."
  },
  "education": [
    {
      "institution": "University of California, Berkeley",
      "degree": "B.S. in Computer Science",
      "field_of_study": "Computer Science",
      "start_date": "2018",
      "end_date": "2022",
      "grade_or_gpa": "3.85/4.0"
    }
  ],
  "technical_skills": {
    "technologies": ["Python", "Go", "C++", "SQL", "FastAPI", "Docker", "Kubernetes", "AWS"]
  },
  "projects": [
    {
      "title": "Distributed Key-Value Store",
      "role": "Lead Developer",
      "description": "Implemented Raft consensus algorithm in Go with 99.99% availability.",
      "technologies": ["Go", "Raft", "gRPC"],
      "link": null
    }
  ],
  "experience": [
    {
      "company": "Stripe",
      "role": "Backend Software Engineer",
      "experience_type": "full_time",
      "start_date": "2022",
      "end_date": "Present",
      "description": "Architected high-throughput payment processing pipeline handling 10k req/sec.",
      "technologies": ["Go", "Kubernetes", "Kafka"]
    }
  ],
  "certifications": ["AWS Certified Solutions Architect"],
  "achievements": ["National Coding Champion 2021"],
  "metadata": {
    "schema_version": "2.0",
    "parser_version": "3.1-hybrid",
    "status": "completed",
    "created_at": "2026-11-28T10:00:00Z",
    "parsed_at": "2026-11-28T10:00:00Z",
    "file_name": "alex_resume.pdf",
    "file_hash": "mock_hash_alex_123",
    "file_size_bytes": 4096,
    "ai_called_for_projects_or_experience": false,
    "ai_used": false,
    "confidence": {
      "profile": 1.0,
      "education": 0.95,
      "skills": 0.92,
      "experience": 0.88,
      "projects": 0.90
    },
    "ai_repairs": [],
    "is_scanned_pdf": false,
    "scanned_pages": []
  }
}
```

---

## 🔒 Security & Privacy

- **Zero Secret Exposure**: `.env` and connection credentials are automatically excluded from version control via `.gitignore`.
- **Bounded LLM Ingestion**: Selective repair sends only unresolved text snippets ($\le 2000$ chars) to OpenAI, minimizing data egress and token footprint.
- **Audited Migrations**: Database mutations are gated behind explicit verification and idempotent dry-run simulation checks.
