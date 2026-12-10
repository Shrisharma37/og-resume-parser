"""
ui/streamlit_app.py
Streamlit Frontend UI for Niyukti Smart AI Resume Parser.
"""

import json
import os
import sys
import time

import streamlit as st

# Ensure root directory is on the path so src imports resolve cleanly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)

from src.ai.openai_repair_client import sanitize_secret_text
from src.database import MongoDBClient
from src.orchestrator import ResumeParserOrchestrator
from src.schemas import to_target_resume_json

st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None,
    },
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
    unsafe_allow_html=True,
)

st.title("📄 Smart AI Resume Parser")
st.caption("Upload any PDF or DOCX resume to extract structured data into standard JSON format.")

# Initialize backend orchestrator in session state (AI configuration is backend-managed only)
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = ResumeParserOrchestrator()

ai_status = st.session_state.orchestrator.get_ai_config_status()
if ai_status.get("ai_configured"):
    st.caption("Pipeline Mode: Hybrid AI Repair enabled (backend-configured).")
else:
    st.caption("Pipeline Mode: Deterministic Local Fast mode (backend AI repair inactive).")

# Initialize MongoDB connection safely (only used if configured in .env)
if "mongo_client" not in st.session_state:
    st.session_state.mongo_client = MongoDBClient()

try:
    mongo_connected = st.session_state.mongo_client.ping()
except Exception:
    mongo_connected = False

uploaded_file = st.file_uploader(
    "Choose a resume file",
    type=["pdf", "docx"],
    help="Supports both digital and text-extractable documents",
)

if uploaded_file is not None:
    col1, _ = st.columns([1, 1])

    with col1:
        st.subheader("📎 File Details")
        st.write(f"**Filename:** `{uploaded_file.name}`")
        st.write(f"**Size:** `{uploaded_file.size / 1024:.2f} KB`")

        parse_button = st.button("🚀 Parse Resume", type="primary", use_container_width=True)

    if parse_button:
        with st.spinner("Processing document through hybrid pipeline..."):
            try:
                start_time = time.time()
                file_bytes = uploaded_file.getvalue()
                result = st.session_state.orchestrator.process_file(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    use_ai=bool(ai_status.get("ai_configured")),
                )
                elapsed = time.time() - start_time
                st.session_state["parsed_result"] = result.model_dump()
                st.success(f"Resume parsed successfully in **{elapsed:.2f}s**!")
            except Exception as e:
                st.error(f"Failed to parse resume: {sanitize_secret_text(str(e))}")

    if "last_upload" in st.session_state and st.session_state.get("last_upload"):
        up = st.session_state["last_upload"]
        cand_msg = f" | Candidate ID: `{up['candidate_id']}`" if up.get("candidate_id") else ""
        st.success(
            f"✅ **MongoDB Stored**: Document ID `{up['document_id']}` ({up['action']}){cand_msg}"
        )

    if "parsed_result" in st.session_state:
        data = st.session_state["parsed_result"]

        if mongo_connected:
            col_btn1, _ = st.columns([1, 2])
            with col_btn1:
                if st.button("💾 Upload / Update in MongoDB", use_container_width=True):
                    try:
                        upload_info = st.session_state.mongo_client.upload_resume(
                            data, sync_candidate=True
                        )
                        st.session_state["last_upload"] = upload_info
                        st.success(
                            f"Uploaded successfully! ID: `{upload_info['document_id']}` ({upload_info['action']})"
                        )
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

        st.divider()
        st.subheader("📋 Parsed JSON Output")

        display_data = to_target_resume_json(data)
        json_str = json.dumps(display_data, indent=2)
        st.json(display_data)
        st.download_button(
            label="📥 Download JSON Output",
            data=json_str,
            file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_parsed.json",
            mime="application/json",
            use_container_width=True,
        )
