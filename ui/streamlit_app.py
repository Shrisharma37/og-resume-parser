"""
ui/streamlit_app.py
Streamlit Frontend UI for Niyukti Smart AI Resume Parser & MongoDB Uploader.

End-User Flow:
    1. Setup & Orchestrator Init -> Reads backend AI status (keys remain backend-only)
    2. Tab 1 (Parse & Upload)    -> Uploads PDF/DOCX -> orchestrator.process_file()
                                     -> Displays Structured View / Raw JSON -> Optional MongoDB upload
    3. Tab 2 (MongoDB Browser)   -> Lists and inspects stored resume documents in MongoDB.
"""

import streamlit as st
import json
import os
import sys

# Ensure root directory is on the path so src imports resolve cleanly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)

from src.ai.openai_repair_client import sanitize_secret_text
from src.orchestrator import ResumeParserOrchestrator
from src.database import MongoDBClient, upload_resume_data
from src.schemas import to_target_resume_json

st.set_page_config(
    page_title="AI Resume Parser & MongoDB Uploader",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': None
    }
)

# Hide Streamlit header (Deploy button, 3-dots menu), sidebar, and footer
st.markdown(
    """
    <style>
        /* Hide Deploy button */
        .stAppDeployButton,
        [data-testid="stAppDeployButton"] {
            display: none !important;
        }

        /* Hide 3-dots menu and header toolbar */
        #MainMenu {
            visibility: hidden !important;
            display: none !important;
        }
        header[data-testid="stHeader"] {
            visibility: hidden !important;
            height: 0% !important;
        }
        [data-testid="stToolbar"] {
            visibility: hidden !important;
            display: none !important;
        }
        [data-testid="stDecoration"] {
            display: none !important;
        }
        [data-testid="stStatusWidget"] {
            visibility: hidden !important;
            display: none !important;
        }

        /* Hide sidebar and sidebar collapse control */
        section[data-testid="stSidebar"],
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        /* Hide footer */
        footer {
            visibility: hidden !important;
            display: none !important;
        }

        /* Adjust top padding since header is hidden */
        .block-container {
            padding-top: 2rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📄 Smart AI Resume Parser")
st.caption("Upload any PDF or DOCX resume to extract structured data into standard JSON format.")

def _without_metadata(doc: dict) -> dict:
    """Return a shallow copy of parsed/stored resume JSON without internal metadata for UI display."""
    return {k: v for k, v in doc.items() if k != "metadata"}


# =========================================================================
# SECTION 1: Backend Orchestrator & MongoDB Client Initialization
# (OpenAI API keys remain strictly backend-managed; UI queries status booleans only.)
# =========================================================================
# Initialize backend orchestrator in session state (AI configuration is backend-managed only)
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = ResumeParserOrchestrator()

ai_status = st.session_state.orchestrator.get_ai_config_status()
if ai_status.get("ai_configured"):
    st.caption("Pipeline Mode: Hybrid AI Repair enabled (backend-configured).")
else:
    st.caption("Pipeline Mode: Deterministic Local Fast mode (backend AI repair inactive).")

# Initialize MongoDB connection safely
if "mongo_client" not in st.session_state:
    st.session_state.mongo_client = MongoDBClient()

try:
    mongo_connected = st.session_state.mongo_client.ping()
except Exception:
    mongo_connected = False

# =========================================================================
# SECTION 2: Main Navigation Tabs (Parse & Upload vs. MongoDB Browser)
# =========================================================================
# Automatic upload is disabled by default
auto_upload = False

# Main tabs: Parser vs Database Explorer
nav_tab1, nav_tab2 = st.tabs(["🚀 Parse & Upload", "📚 MongoDB Resumes Browser"])

with nav_tab1:
    uploaded_file = st.file_uploader(
        "Choose a resume file",
        type=["pdf", "docx"],
        help="Supports both digital and text-extractable documents"
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📎 File Details")
            st.write(f"**Filename:** `{uploaded_file.name}`")
            st.write(f"**Size:** `{uploaded_file.size / 1024:.2f} KB`")

            parse_button = st.button("🚀 Parse Resume", type="primary", use_container_width=True)

        if parse_button:
            import time
            with st.spinner("Processing document through hybrid pipeline..."):
                try:
                    start_time = time.time()
                    file_bytes = uploaded_file.getvalue()
                    result = st.session_state.orchestrator.process_file(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                        use_ai=bool(ai_status.get("ai_configured"))
                    )
                    elapsed = time.time() - start_time
                    st.session_state["parsed_result"] = result.model_dump()
                    st.session_state["parsed_model"] = result
                    st.success(f"Resume parsed successfully in **{elapsed:.2f}s**!")

                    # Auto-upload if enabled and MongoDB connected
                    if auto_upload and mongo_connected:
                        with st.spinner("Uploading to MongoDB..."):
                            upload_info = st.session_state.mongo_client.upload_resume(result, sync_candidate=True)
                            st.session_state["last_upload"] = upload_info
                            st.toast(f"Saved to MongoDB ({upload_info['action']})", icon="✅")

                except Exception as e:
                    st.error(f"Failed to parse resume: {sanitize_secret_text(str(e))}")

        if "last_upload" in st.session_state and st.session_state.get("last_upload"):
            up = st.session_state["last_upload"]
            cand_msg = f" | Candidate ID: `{up['candidate_id']}`" if up.get("candidate_id") else ""
            st.success(
                f"✅ **MongoDB Stored**: Document ID `{up['document_id']}` ({up['action']}){cand_msg} "
                f"in `{st.session_state.mongo_client.db_name}.{st.session_state.mongo_client.collection_name}`"
            )

        if "parsed_result" in st.session_state:
            data = st.session_state["parsed_result"]

            col_btn1, col_btn2 = st.columns([1, 2])
            with col_btn1:
                if mongo_connected:
                    if st.button("💾 Upload / Update in MongoDB", use_container_width=True):
                        try:
                            upload_info = st.session_state.mongo_client.upload_resume(data, sync_candidate=True)
                            st.session_state["last_upload"] = upload_info
                            st.success(f"Uploaded successfully! ID: `{upload_info['document_id']}` ({upload_info['action']})")
                        except Exception as exc:
                            st.error(f"Upload failed: {exc}")

            st.divider()
            st.subheader("📋 Parsed Sections")

            tab_preview, tab_json = st.tabs(["Structured View", "Raw JSON"])

            with tab_preview:
                profile = data.get("profile", {})
                st.markdown(f"### {profile.get('full_name') or 'Candidate Profile'}")

                p_cols = st.columns(5)
                p_cols[0].markdown(f"**Email:** {profile.get('email') or '—'}")
                p_cols[1].markdown(f"**Phone:** {profile.get('phone') or '—'}")
                p_cols[2].markdown(f"**Location:** {profile.get('location') or '—'}")

                linkedin_url = profile.get("linkedin_url")
                linkedin_display = f"[LinkedIn]({linkedin_url})" if linkedin_url else "—"
                p_cols[3].markdown(f"**LinkedIn:** {linkedin_display}")

                github_url = profile.get("github_url")
                github_display = f"[GitHub]({github_url})" if github_url else "—"
                p_cols[4].markdown(f"**GitHub:** {github_display}")

                if profile.get("portfolio_url"):
                    st.markdown(f"**Portfolio / Website:** [{profile.get('portfolio_url')}]({profile.get('portfolio_url')})")

                if profile.get("summary"):
                    st.info(f"**Summary:** {profile.get('summary')}")

                st.markdown("#### 🎓 Education")
                education = data.get("education", [])
                if education:
                    for edu in education:
                        deg = edu.get("degree") or "Degree"
                        inst = edu.get("institution") or "Institution"
                        with st.expander(f"**{deg}** — {inst}"):
                            dates = f"{edu.get('start_date') or ''} - {edu.get('end_date') or ''}".strip(" -")
                            if dates:
                                st.caption(f"Dates: {dates}")
                            if edu.get("grade_or_gpa"):
                                st.write(f"**Grade / GPA:** `{edu.get('grade_or_gpa')}`")
                            if edu.get("field_of_study"):
                                st.write(f"**Field of Study:** {edu.get('field_of_study')}")
                else:
                    st.caption("No education records detected.")

                st.markdown("#### 🛠️ Technical Skills")
                skills = data.get("technical_skills", {}).get("technologies", [])
                if skills:
                    st.write(", ".join([f"`{skill}`" for skill in skills]))
                else:
                    st.caption("No technical skills detected.")

                st.markdown("#### 📂 Projects")
                projects = data.get("projects", [])
                if projects:
                    for proj in projects:
                        p_name = proj.get("name") or proj.get("title") or "Project"
                        p_sub = f" — {proj.get('subtitle')}" if proj.get("subtitle") and proj.get("subtitle") not in p_name else ""
                        with st.expander(f"**{p_name}{p_sub}** ({proj.get('role') or 'Developer'})"):
                            st.write(proj.get("description") or "No description provided.")
                            if proj.get("problem_statement"):
                                st.write(f"**Problem:** {proj.get('problem_statement')}")
                            if proj.get("features"):
                                st.write(f"**Features:** {', '.join(proj.get('features'))}")
                            if proj.get("achievements"):
                                st.write(f"**Achievements:** {', '.join(proj.get('achievements'))}")
                            if proj.get("url") or proj.get("link"):
                                p_url = proj.get("url") or proj.get("link")
                                st.markdown(f"**URL:** [{p_url}]({p_url})")
                            if proj.get("technologies"):
                                st.caption(f"Tech: {', '.join(proj.get('technologies'))}")
                else:
                    st.caption("No projects detected.")

                st.markdown("#### 💼 Experience")
                experiences = data.get("experience", [])
                if experiences:
                    for exp in experiences:
                        comp_label = exp.get("organization") or exp.get("company") or "Organization"
                        with st.expander(f"**{exp.get('role') or 'Role'}** at {comp_label}"):
                            st.caption(f"Dates: {exp.get('start_date') or 'N/A'} - {exp.get('end_date') or 'N/A'} ({exp.get('employment_type') or exp.get('experience_type')})")
                            st.write(exp.get("description") or "")
                            if exp.get("achievements"):
                                st.write(f"**Achievements:** {', '.join(exp.get('achievements'))}")
                            if exp.get("technologies"):
                                st.caption(f"Tech: {', '.join(exp.get('technologies'))}")
                else:
                    st.caption("No experience records detected.")

                st.markdown("#### 🏆 Achievements")
                ach_details = data.get("achievement_details") or []
                ach_raw = data.get("achievements") or []
                if ach_details:
                    for a in ach_details:
                        st.markdown(f"- **{a.get('title')}**" + (f" ({a.get('score')})" if a.get("score") else ""))
                elif ach_raw:
                    for a in ach_raw:
                        st.markdown(f"- {a}")
                else:
                    st.caption("No achievements detected.")

                st.markdown("#### 📜 Certifications")
                cert_details = data.get("certification_details") or []
                cert_raw = data.get("certifications") or []
                if cert_details:
                    for c in cert_details:
                        issuer = f" — {c.get('issuing_organization')}" if c.get("issuing_organization") else ""
                        yr = f" ({c.get('year')})" if c.get("year") else ""
                        st.markdown(f"- **{c.get('name')}**{issuer}{yr}")
                elif cert_raw:
                    for c in cert_raw:
                        st.markdown(f"- {c}")
                else:
                    st.caption("No certifications detected.")

            with tab_json:
                # Serialize into strict nested placement JSON format (without internal metadata).
                # To revive previous flat JSON output without metadata, use: display_data = _without_metadata(data)
                display_data = to_target_resume_json(data)
                json_str = json.dumps(display_data, indent=2)
                st.json(display_data)
                st.download_button(
                    label="📥 Download JSON Output",
                    data=json_str,
                    file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_parsed.json",
                    mime="application/json",
                    use_container_width=True
                )

with nav_tab2:
    st.subheader("📚 Saved Resumes in MongoDB")
    if not mongo_connected:
        st.warning("MongoDB is currently disconnected. Please verify connection credentials in `.env`.")
    else:
        col_ref, _ = st.columns([1, 4])
        with col_ref:
            if st.button("🔄 Refresh Database List"):
                st.rerun()

        try:
            stored_resumes = st.session_state.mongo_client.list_resumes(limit=50)
            if not stored_resumes:
                st.info("No resumes found in the database yet. Parse and upload one above!")
            else:
                st.write(f"Showing **{len(stored_resumes)}** recent resume(s):")
                for r in stored_resumes:
                    doc_id = r.get("_id")
                    name = r.get("profile", {}).get("full_name") or "Unnamed Candidate"
                    email = r.get("profile", {}).get("email") or "No Email"
                    file_name = r.get("metadata", {}).get("file_name") or "Unknown file"
                    uploaded_at = r.get("uploaded_at") or r.get("metadata", {}).get("parsed_at", "N/A")

                    with st.expander(f"👤 **{name}** ({email}) — *{file_name}* [ID: `{doc_id}`]"):
                        c1, c2 = st.columns(2)
                        with c1:
                            st.write(f"**File:** `{file_name}`")
                            st.write(f"**File Hash:** `{r.get('metadata', {}).get('file_hash', 'N/A')}`")
                            st.write(f"**Schema Version:** `{r.get('metadata', {}).get('schema_version', '1.0')}`")
                            st.write(f"**Uploaded:** {uploaded_at}")
                        with c2:
                            tech_skills = r.get("technical_skills", {}).get("technologies", [])
                            st.write(f"**Skills:** {', '.join(tech_skills) if tech_skills else 'None detected'}")
                            st.write(f"**Total Projects:** {len(r.get('projects', []))}")
                            st.write(f"**Total Experience Entries:** {len(r.get('experience', []))}")

                        st.markdown("##### Complete Document JSON")
                        st.json(to_target_resume_json(r))
        except Exception as e:
            st.error(f"Error loading resumes from MongoDB: {e}")
