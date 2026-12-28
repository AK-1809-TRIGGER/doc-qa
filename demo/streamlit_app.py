"""Public offline demo. No hosted LLM keys, persistence or shared user cache."""
import sys
from pathlib import Path

import streamlit as st

# Support Streamlit Community Cloud's nested entry point and local invocation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docqa.retrieval import RetrievalIndex
from demo.demo_support import (
    MAX_QUESTION_CHARS,
    MAX_UPLOAD_BYTES,
    bounded_chunks,
    sample_pages,
    sample_pdf_bytes,
    text_pages,
)

st.set_page_config(page_title="DocQA | Source-cited retrieval", page_icon="📚")
st.title("DocQA · Find evidence in a document")
st.write(
    "An offline retrieval demonstration: ask a question, then inspect ranked passages "
    "and page/chunk citations. Compare a TF-IDF baseline with a local LSA retriever."
)
st.info(
    "No paid API or account key needed. This public app returns source excerpts, "
    "not an LLM-generated answer. Similarity scores are not factual confidence."
)
st.caption(
    "Portfolio project with AI-assisted improvements · "
    "[Source, architecture and tests](https://github.com/AK-1809-TRIGGER/doc-qa)"
)

source = st.radio(
    "Document source",
    ["Fictional Orion Library handbook (PDF)", "Your own non-sensitive plain text"],
)
use_sample = source.startswith("Fictional")
upload = None
if use_sample:
    try:
        st.download_button(
            "Download sample PDF",
            data=sample_pdf_bytes(),
            file_name="orion-library-handbook.pdf",
            mime="application/pdf",
        )
    except (OSError, ValueError):
        st.error("The bundled example is unavailable.")
        st.stop()
    st.caption("Six short fictional pages; no personal or real-customer data.")
    st.caption(
        "Try: What does an annual membership cost? · When is the library closed? · "
        "What deposit is required for a private meeting? · Who discovered penicillin?"
    )
else:
    st.warning(
        "Only use non-sensitive text. Uploads and questions are transmitted to the "
        "Streamlit server. This app does not save them, send them to an LLM, "
        "or use a shared data cache. Use the local CLI for arbitrary PDFs or "
        "private documents; public PDF upload is disabled."
    )
    upload = st.file_uploader(
        "UTF-8 text file (up to 128 KiB / 60,000 characters)",
        type=["txt"], accept_multiple_files=False, max_upload_size=1,
    )

with st.form("search_form"):
    method = st.radio("Retriever", ["TF-IDF (lexical)", "LSA (local dense)"], horizontal=True)
    question = st.text_input(
        "Question",
        value="What does an annual membership cost?" if use_sample else "",
        max_chars=MAX_QUESTION_CHARS,
        key="question_sample" if use_sample else "question_text",
    )
    top_k = st.slider("Maximum passages", min_value=1, max_value=5, value=3)
    submitted = st.form_submit_button("Find evidence", type="primary")

if submitted:
    try:
        if not question.strip() or len(question) > MAX_QUESTION_CHARS:
            raise ValueError("Enter a question of 1–500 characters.")
        if use_sample:
            pages = sample_pages()
        else:
            if upload is None:
                raise ValueError("Choose a UTF-8 text file first.")
            if upload.size > MAX_UPLOAD_BYTES:
                raise ValueError("Text file exceeds the 128 KiB limit.")
            pages = text_pages(upload.getvalue())

        chunks = bounded_chunks(pages)
        selected_method = "lsa" if method.startswith("LSA") else "tfidf"
        index = RetrievalIndex(chunks, selected_method)
        threshold = 0.35 if selected_method == "lsa" else 0.08
        hits = index.search(question, top_k=top_k, min_score=threshold)
    except ValueError as exc:
        # Known validation errors from our retriever and bounds do not contain
        # document contents. Do not expose internal exception traces.
        st.warning(str(exc))
    except Exception:
        st.error("Retrieval could not finish. Try the fictional PDF or a smaller text file.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Pages", len(pages))
        col2.metric("Indexed chunks", len(chunks))
        col3.metric("Retrieved passages", len(hits))
        st.caption(f"{selected_method.upper()} · minimum cosine score {threshold:.2f}")
        if not hits:
            st.warning(
                "No matching evidence was found at this threshold. "
                "The document may not contain the answer, or retrieval may have missed it."
            )
        else:
            st.subheader("Ranked source excerpts")
            for rank, hit in enumerate(hits, 1):
                with st.container(border=True):
                    st.write(f"**#{rank} · [{hit.citation}] · cosine {hit.score:.3f}**")
                    st.text(hit.text)
            st.caption(
                "Inspect these excerpts before drawing a conclusion. "
                "A relevant-looking passage does not prove a question is answerable."
            )

with st.expander("How retrieval works"):
    st.write(
        "TF-IDF uses lexical word and phrase features. LSA learns a small local dense "
        "space using truncated SVD; it is not a neural embedding/vector database. "
        "Chunks retain page and chunk IDs. All retrieval is performed on "
        "the Streamlit server; no LLM provider is called."
    )
    st.write(
        "The sample PDF contains embedded text. Image-only PDFs require OCR; "
        "the repository's local CLI handles regular PDFs with extraction and size checks. "
        "This shared demo is not a production document service."
    )
