# Niyukti Resume Parser Evaluation Report — Mode: `hybrid_accurate`

> **SCOPE NOTICE:** SYNTHETIC FRAMEWORK VALIDATION ONLY — Do not interpret synthetic scores as real-world parsing accuracy.

- **Generated:** `2026-12-03T15:24:38.245599+00:00`
- **Processing Mode:** `hybrid_accurate`
- **Tesseract OCR Available:** `False`
- **AI Execution Status:** `ai_client_unavailable` (`ai_client_available=False`, `planned_repair_targets=21`, `ai_invoked_resumes=0`)

> **AI FALLBACK NOTICE:** `OpenAIRepairClient` is unavailable (missing `OPENAI_API_KEY` or SDK client). `21` planned repair targets across parsed resumes were NOT submitted to an LLM, so these numbers reflect deterministic local fallback only — not live AI repair.

## 1. Execution & OCR Summary

| Bucket | Count |
|---|---:|
| Total Resumes Evaluated | 10 |
| Parsed Successfully | 8 |
| Non-OCR Resumes Parsed | 8 / 8 |
| Scanned PDFs — OCR Succeeded | 0 |
| Scanned PDFs — OCR Unavailable | 2 |
| Genuine Parsing Failures | 0 |

## 2. Accuracy, Precision, Recall & Grounding Metrics

| Metric | Score | Details |
|---|---:|---|
| Overall Parsing Success Rate | 80.0% | 8 / 10 resumes |
| Digital (Non-OCR) Parsing Success Rate | 100.0% | 8 / 8 digital resumes |
| Name Extraction Accuracy | 87.5% | 7/8 (OCR-unavailable & missing excluded) |
| Email Extraction Accuracy | 100.0% | 8/8 (OCR-unavailable & missing excluded) |
| Phone Extraction Accuracy | 85.7% | 6/7 (OCR-unavailable & missing excluded) |
| Education Precision / Recall | 100.0% / 100.0% | TP=11, FP=0, FN=0 |
| Experience Precision / Recall | 100.0% / 100.0% | TP=8, FP=0, FN=0 |
| Project Precision / Recall | 100.0% / 90.0% | TP=9, FP=0, FN=1 |
| Skill Precision / Recall / F1 | 93.2% / 94.8% / 94.0% | TP=55, FP=4, FN=3 |
| Unsupported Skill Extraction Rate | 3.4% | 2 / 59 extracted skills |
| Forbidden Skill Leakage Rate | 0.0% | 0 / 17 parsed traps (19 in full dataset; 2 in OCR-unavailable) |
| Evidence Traceability Accuracy | 95.1% | 155 / 163 claims traceable |
| Evidence Semantic Support Accuracy | 95.1% | 155 / 163 snippets semantically supportive |
| Combined Evidence-Grounding Accuracy | 95.1% | 155 / 163 traceable + supported |

## 3. Missing Info & AI Repair Telemetry

- **Correctly Abstained Absent Units (not counted in extraction accuracy):** `5`
- **False Fabrications on Missing Fields:** `None`
- **AI Client Available:** `False`
- **AI Execution Status:** `ai_client_unavailable`
- **Planned Repair Targets vs Executed:** `21 planned` / `0 resumes invoked` (`0 applied`)
- **AI Repairs Accepted / Rejected:** `0 accepted` / `0 rejected`
- **AI Invocation Errors:** `0`

## 4. Per-Resume Breakdown

| Sample ID | Format / Layout | Outcome | OCR Status | Skills F1 | Grounding | AI Status / Error |
|---|---|---|---|---:|---:|---|
| `syn_01_single_col_backend` | `pdf` / `single_column` | `success` | `not_required` | 95.7% | 96.4% | ai_client_unavailable (plan=1) |
| `syn_02_two_column_ml` | `pdf` / `two_column` | `success` | `not_required` | 100.0% | 85.7% | ai_client_unavailable (plan=5) |
| `syn_03_docx_tables_fullstack` | `docx` / `table_heavy` | `success` | `not_required` | 90.0% | 92.3% | ai_client_unavailable (plan=2) |
| `syn_04_glued_header_unicode` | `pdf` / `glued_header` | `success` | `not_required` | 100.0% | 96.0% | ai_client_unavailable (plan=5) |
| `syn_05_minimal_missing_fields` | `pdf` / `minimal_sparse` | `success` | `not_required` | 100.0% | 100.0% | ai_client_unavailable (plan=1) |
| `syn_06_docx_semantic_multi_project` | `docx` / `single_column` | `success` | `not_required` | 90.9% | 100.0% | ai_client_unavailable (plan=4) |
| `syn_07_non_technical_leadership` | `pdf` / `single_column` | `success` | `not_required` | 72.7% | 100.0% | ai_client_unavailable (plan=2) |
| `syn_08_docx_nonstandard_headers` | `docx` / `nonstandard_headers` | `success` | `not_required` | 100.0% | 100.0% | ai_client_unavailable (plan=1) |
| `syn_09_scanned_clean_pdf` | `scanned_pdf` / `scanned_single_page` | `ocr_unavailable` | `ocr_unavailable` | N/A | N/A | skipped_ocr_unavailable (plan=0) |
| `syn_10_scanned_multi_page` | `scanned_pdf` / `scanned_multi_page` | `ocr_unavailable` | `ocr_unavailable` | N/A | N/A | skipped_ocr_unavailable (plan=0) |

## 5. Field & Evidence Audit Details (Errors, Absences & Diagnostics)

| Sample ID | Field / Entity | Expected Value | Extracted Value | Status | Error Category | Source Evidence |
|---|---|---|---|---|---|---|
| `syn_01_single_col_backend` | `profile.full_name` | Rohan Verma | Rohan Verma | `correct` | `-` | Rohan Verma rohan.verma@example.com |
| `syn_01_single_col_backend` | `profile.email` | rohan.verma@example.com | rohan.verma@example.com | `correct` | `-` | Rohan Verma rohan.verma@example.com / +1-555-0141 / Austin, |
| `syn_01_single_col_backend` | `profile.phone` | +1-555-0141 | - | `incorrect` | `missed_field` |  |
| `syn_01_single_col_backend` | `education[0]` | B.S. @ University of Texas at Austin | B.S @ University of Texas | `correct` | `-` | rage systems.  EDUCATION University of Texas at Austin B.S. in Comput |
| `syn_01_single_col_backend` | `experience[0]` | Backend Engineer @ CloudScale Labs | Backend Engineer @ CloudScale Labs | `correct` | `-` | CloudScale Labs / Backend Engineer / Jul 2023 - Present • Designed REST API endpoints in FastAPI for customer billing wi |
| `syn_01_single_col_backend` | `experience[1]` | Software Engineering Intern @ Nimbus Systems | Software Engineering Intern @ Nimbus Systems | `correct` | `-` | Nimbus Systems / Software Engineering Intern / May 2022 - Aug 2022 • Built automated deployment scripts in Python and wr |
| `syn_01_single_col_backend` | `projects[0]` | LedgerFlow — Transaction Audit Engine | LedgerFlow — Transaction Audit Engine | `correct` | `-` | LedgerFlow · Transaction Audit Engine • Built event ingestion pipelines in Go and PostgreSQL. |
| `syn_01_single_col_backend` | `skills.technical` | ['API Development', 'Authentication', 'Docker', 'FastAPI', 'Git', 'Go', 'PostgreSQL', 'Pytest', 'Python', 'SQL', 'Unit T | ['API Development', 'Authentication', 'Docker', 'FastAPI', 'Git', 'Go', 'PostgreSQL', 'Pytest', 'Python', 'REST API', 'S | `incorrect` | `skill_mismatch_or_unsupported` | missed=[], extra=['REST API'], unsupported=['REST API:ungrounded_or_unexpected_skill'] |
| `syn_01_single_col_backend` | `evidence.projects[0].title` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_02_two_column_ml` | `profile.full_name` | Ananya Nair | - | `incorrect` | `missed_field` |  |
| `syn_02_two_column_ml` | `profile.email` | ananya.nair@example.org | ananya.nair@example.org | `correct` | `-` | Nair / ML & NLP Engineer ananya.nair@example.org / +91 9000000021 EDUCATI |
| `syn_02_two_column_ml` | `profile.phone` | +91 9000000021 | +91 9000000021 | `correct` | `-` | nanya.nair@example.org / +91 9000000021 EDUCATION IIT Madras M.T |
| `syn_02_two_column_ml` | `education[0]` | M.Tech @ IIT Madras | M.Tech @ IIT Madras | `correct` | `-` | +91 9000000021 EDUCATION IIT Madras M.Tech in Data Science 2 |
| `syn_02_two_column_ml` | `education[1]` | B.Tech @ NIT Calicut | B.Tech @ NIT Calicut | `correct` | `-` | 22 - 2024 / CGPA: 9.2/10 NIT Calicut B.Tech in Computer Scien |
| `syn_02_two_column_ml` | `experience[0]` | ML Engineer @ VectorMind Research | ML Engineer @ VectorMind Research | `correct` | `-` | VectorMind Research / ML Engineer / Jul 2024 - Present • Trained document embedding pipelines in Python and PyTorch. • D |
| `syn_02_two_column_ml` | `projects[0]` | DocSearch — Hybrid Retrieval Assistant | DocSearch — Hybrid Retrieval Assistant | `correct` | `-` | DocSearch · Hybrid Retrieval Assistant • Built vector and lexical search using ChromaDB and Python. • Evaluated retrieva |
| `syn_02_two_column_ml` | `projects[1]` | VisionLane — Real-Time Road Segmentation | VisionLane — Real-Time Road Segmentation | `correct` | `-` | VisionLane · Real-Time Road Segmentation • Implemented frame processing with OpenCV and NumPy. |
| `syn_02_two_column_ml` | `skills.technical` | ['ChromaDB', 'Docker', 'Git', 'NumPy', 'OpenCV', 'Pandas', 'PyTorch', 'Python', 'SQL', 'Scikit-Learn'] | ['ChromaDB', 'Docker', 'Git', 'NumPy', 'OpenCV', 'Pandas', 'PyTorch', 'Python', 'SQL', 'Scikit-Learn'] | `correct` | `-` | All 10 skills verified with grounded evidence. |
| `syn_02_two_column_ml` | `evidence.profile.linkedin_url` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_02_two_column_ml` | `evidence.profile.github_url` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_02_two_column_ml` | `evidence.projects[0].title` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_02_two_column_ml` | `evidence.projects[1].title` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_03_docx_tables_fullstack` | `profile.full_name` | Kiran Kulkarni | Kiran Kulkarni | `correct` | `-` | Kiran Kulkarni kiran.kulkarni@example.e |
| `syn_03_docx_tables_fullstack` | `profile.email` | kiran.kulkarni@example.edu | kiran.kulkarni@example.edu | `correct` | `-` | Kiran Kulkarni kiran.kulkarni@example.edu • (555) 018-2233 • Seatt |
| `syn_03_docx_tables_fullstack` | `profile.phone` | (555) 018-2233 | (555) 018-2233 | `correct` | `-` | n.kulkarni@example.edu • (555) 018-2233 • Seattle, WA linkedin.c |
| `syn_03_docx_tables_fullstack` | `education[0]` | B.S. @ University of Washington | B.S @ University of Washington | `correct` | `-` | egree / Duration / Score University of Washington / B.S. in Informatics / |
| `syn_03_docx_tables_fullstack` | `education[1]` | High School Diploma @ Lincoln High School | Diploma @ Lincoln High School | `correct` | `-` | / 2019 - 2023 / 3.9/4.0 Lincoln High School / High School Diploma / |
| `syn_03_docx_tables_fullstack` | `experience[0]` | Full-Stack Developer @ BrightCart Commerce | Full-Stack Developer @ BrightCart Commerce | `correct` | `-` | BrightCart Commerce / Full-Stack Developer / Jan 2023 - Aug 2025 • Developed checkout workflows in React, TypeScript, an |
| `syn_03_docx_tables_fullstack` | `projects[0]` | PulseBoard — Incident Status Dashboard | PulseBoard — Incident Status Dashboard | `correct` | `-` | PulseBoard — Incident Status Dashboard • Built live alerting views in Next.js backed by Express.js APIs. |
| `syn_03_docx_tables_fullstack` | `skills.technical` | ['API Development', 'Docker', 'Express.js', 'Jest', 'Next.js', 'Node.js', 'PostgreSQL', 'React', 'Tailwind CSS', 'TypeSc | ['Docker', 'Express.js', 'Jest', 'Next.js', 'Node.js', 'PostgreSQL', 'React', 'Tailwind CSS', 'TypeScript'] | `incorrect` | `skill_mismatch_or_unsupported` | missed=['API Development', 'Unit Testing'], extra=[], unsupported=[] |
| `syn_03_docx_tables_fullstack` | `evidence.profile.linkedin_url` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_03_docx_tables_fullstack` | `evidence.profile.github_url` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_04_glued_header_unicode` | `profile.full_name` | José García | José García | `correct` | `-` | +91 9000000041JOSÉ GARCÍA # jose.garcia@example.or |
| `syn_04_glued_header_unicode` | `profile.email` | jose.garcia@example.org | jose.garcia@example.org | `correct` | `-` | 9000000041JOSÉ GARCÍA # jose.garcia@example.org  EDUCATION 2027   B.Tech |
| `syn_04_glued_header_unicode` | `profile.phone` | +91 9000000041 | +91 9000000041 | `correct` | `-` | +91 9000000041JOSÉ GARCÍA # jose.garcia |
| `syn_04_glued_header_unicode` | `education[0]` | B.Tech @ National Institute of Technology | B.Tech @ National Institute of Technology | `correct` | `-` | 7   B.Tech CSE           National Institute of Technology  8.64/10 2023   Class XI |
| `syn_04_glued_header_unicode` | `education[1]` | Class XII @ Central Academy | Class XII @ Central Academy | `correct` | `-` | 23   Class XII           Central Academy          93.8% 2021   Cl |
| `syn_04_glued_header_unicode` | `education[2]` | Class X @ Central Academy | Class X @ Central Academy | `correct` | `-` | 23   Class XII           Central Academy          93.8% 2021   Cl |
| `syn_04_glued_header_unicode` | `experience[0]` | Backend Intern @ FinBridge Labs | Backend Intern @ FinBridge Labs | `correct` | `-` | FinBridge Labs / Backend Intern / Feb 2025 - Apr 2025 • Implemented transaction webhooks in FastAPI and Python. |
| `syn_04_glued_header_unicode` | `experience[1]` | CloudOps Virtual Intern @ N/A | CloudOps Virtual Intern @ N/A | `correct` | `-` | CloudOps Virtual Intern Jan 2026 • Completed hands-on workflow automation labs using Docker. |
| `syn_04_glued_header_unicode` | `projects[0]` | Python Utility — Log Rotation Runner | Python Utility — Log Rotation Runner | `correct` | `-` | Python Utility · Log Rotation Runner • Automated daily server log compression and cleanup via Bash and cron. |
| `syn_04_glued_header_unicode` | `projects[1]` | FleetView | FleetView | `correct` | `-` | FleetView • Built a React dashboard showing container health metrics. |
| `syn_04_glued_header_unicode` | `skills.technical` | ['Bash/Shell', 'Docker', 'FastAPI', 'Git', 'Java', 'Python', 'React'] | ['Bash/Shell', 'Docker', 'FastAPI', 'Git', 'Java', 'Python', 'React'] | `correct` | `-` | All 7 skills verified with grounded evidence. |
| `syn_04_glued_header_unicode` | `evidence.projects[0].title` | traceable + semantically supportive snippet | <empty> | `incorrect` | `evidence_empty_evidence_snippet` | traceable=False, semantic=False |
| `syn_05_minimal_missing_fields` | `profile.full_name` | Deepak Joshi | Deepak Joshi | `correct` | `-` | Deepak Joshi deepak.joshi@example.com |
| `syn_05_minimal_missing_fields` | `profile.email` | deepak.joshi@example.com | deepak.joshi@example.com | `correct` | `-` | Deepak Joshi deepak.joshi@example.com Bengaluru, India  EDUCAT |
| `syn_05_minimal_missing_fields` | `profile.phone` | - | - | `absent_correctly_abstained` | `-` | (not counted as extraction success) |
| `syn_05_minimal_missing_fields` | `education[0]` | B.E. @ Visvesvaraya Technological University | B.E @ Visvesvaraya Technological University | `correct` | `-` | Science / 2021 - 2025 / Visvesvaraya Technological University / CGPA: 8.1/10  SKILLS J |
| `syn_05_minimal_missing_fields` | `skills.technical` | ['Git', 'Java', 'SQL'] | ['Git', 'Java', 'SQL'] | `correct` | `-` | All 3 skills verified with grounded evidence. |
| `syn_06_docx_semantic_multi_project` | `profile.full_name` | Neha Sharma | Neha Sharma | `correct` | `-` | Neha Sharma neha.sharma@example.com |
| `syn_06_docx_semantic_multi_project` | `profile.email` | neha.sharma@example.com | neha.sharma@example.com | `correct` | `-` | Neha Sharma neha.sharma@example.com / +91 9000000061 SKILLS |
| `syn_06_docx_semantic_multi_project` | `profile.phone` | +91 9000000061 | +91 9000000061 | `correct` | `-` | eha.sharma@example.com / +91 9000000061 SKILLS Python, Django, P |
| `syn_06_docx_semantic_multi_project` | `projects[0]` | OrderHub — Order Management Service | OrderHub — Order Management Service | `correct` | `-` | OrderHub — Order Management Service • Created REST API endpoints in Django and integrated PostgreSQL for persistence. •  |
| `syn_06_docx_semantic_multi_project` | `projects[1]` | AccessGate | AccessGate | `correct` | `-` | AccessGate • Implemented user authentication with login, signup, and role-based access control. • Project C benchmark no |
| `syn_06_docx_semantic_multi_project` | `skills.technical` | ['API Development', 'Authentication', 'Django', 'PostgreSQL', 'Python'] | ['API Development', 'Authentication', 'Django', 'PostgreSQL', 'Python', 'REST API'] | `incorrect` | `skill_mismatch_or_unsupported` | missed=[], extra=['REST API'], unsupported=['REST API:ungrounded_or_unexpected_skill'] |
| `syn_07_non_technical_leadership` | `profile.full_name` | Siddharth Menon | Siddharth Menon | `correct` | `-` | Siddharth Menon siddharth.menon@example. |
| `syn_07_non_technical_leadership` | `profile.email` | siddharth.menon@example.org | siddharth.menon@example.org | `correct` | `-` | Siddharth Menon siddharth.menon@example.org / +91 9000000071 / Pune, |
| `syn_07_non_technical_leadership` | `profile.phone` | +91 9000000071 | +91 9000000071 | `correct` | `-` | arth.menon@example.org / +91 9000000071 / Pune, India  EDUCATION |
| `syn_07_non_technical_leadership` | `education[0]` | B.Tech @ Symbiosis Institute of Technology | B.Tech @ Symbiosis Institute of Technology | `correct` | `-` | / Pune, India  EDUCATION Symbiosis Institute of Technology / B.Tech in Computer Sci |
| `syn_07_non_technical_leadership` | `experience[0]` | Business Data Analyst @ InsightGrid Analytics | Business Data Analyst @ InsightGrid Analytics | `correct` | `-` | InsightGrid Analytics / Business Data Analyst / Jun 2024 - Present • Automated weekly KPI dashboards using SQL, Pandas,  |
| `syn_07_non_technical_leadership` | `projects[0]` | Customer Churn Cohort Study | Customer Churn Cohort Study | `correct` | `-` | Customer Churn Cohort Study • Built cohort retention tables in SQL and Python for subscription analytics. |
| `syn_07_non_technical_leadership` | `skills.technical` | ['Excel', 'Pandas', 'Python', 'SQL', 'Tableau'] | ['Agile', 'Pandas', 'Python', 'SQL', 'Scrum', 'Tableau'] | `incorrect` | `skill_mismatch_or_unsupported` | missed=['Excel'], extra=['Agile', 'Scrum'], unsupported=[] |
| `syn_08_docx_nonstandard_headers` | `profile.full_name` | Meera Deshpande | Meera Deshpande | `correct` | `-` | Meera Deshpande meera.deshpande@example. |
| `syn_08_docx_nonstandard_headers` | `profile.email` | meera.deshpande@example.com | meera.deshpande@example.com | `correct` | `-` | Meera Deshpande meera.deshpande@example.com / +91 9000000081 / Hyder |
| `syn_08_docx_nonstandard_headers` | `profile.phone` | +91 9000000081 | +91 9000000081 | `correct` | `-` | .deshpande@example.com / +91 9000000081 / Hyderabad, India CORE |
| `syn_08_docx_nonstandard_headers` | `education[0]` | B.Tech @ Jawaharlal Nehru Technological University | B.Tech @ Jawaharlal Nehru Technological University | `correct` | `-` | API ACADEMIC BACKGROUND Jawaharlal Nehru Technological University — B.Tech ECE (2018 - 202 |
| `syn_08_docx_nonstandard_headers` | `experience[0]` | Software Engineer @ Swift Corp | Software Engineer @ Swift Corp | `correct` | `-` | Swift Corp / Software Engineer / Jul 2022 - Present • Built backend billing services in Java and Spring Boot backed by M |
| `syn_08_docx_nonstandard_headers` | `projects[0]` | Invoice Reconciliation Tool | - | `incorrect` | `missed_entity` |  |
| `syn_08_docx_nonstandard_headers` | `skills.technical` | ['API Development', 'Git', 'Java', 'MySQL', 'REST API', 'Spring Boot'] | ['API Development', 'Git', 'Java', 'MySQL', 'REST API', 'Spring Boot'] | `correct` | `-` | All 6 skills verified with grounded evidence. |
| `syn_09_scanned_clean_pdf` | `profile.full_name` | Arjun Malhotra | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
| `syn_09_scanned_clean_pdf` | `profile.email` | arjun.malhotra@example.com | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
| `syn_09_scanned_clean_pdf` | `profile.phone` | +91 9000000091 | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
| `syn_10_scanned_multi_page` | `profile.full_name` | Priya Deshmukh | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
| `syn_10_scanned_multi_page` | `profile.email` | priya.deshmukh@example.org | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
| `syn_10_scanned_multi_page` | `profile.phone` | +1-555-0192 | - | `incorrect` | `ocr_unavailable` | Scanned PDF has no text layer and Tesseract OCR is unavailable. |
