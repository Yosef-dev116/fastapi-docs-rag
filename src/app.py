"""Streamlit UI: ask a question, see the grounded answer, its citations, and confidence."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from verify import verify_answer

st.set_page_config(page_title="FastAPI Docs Q&A", page_icon="📚")

st.title("📚 FastAPI Docs Q&A")
st.caption(
    "Hybrid (dense + sparse) retrieval over the FastAPI tutorial docs, "
    "with cited, fact-checked answers."
)

question = st.text_input(
    "Ask a question about FastAPI",
    placeholder="e.g. How do I add a background task in FastAPI?",
)

if question:
    with st.spinner("Retrieving docs and generating a grounded answer..."):
        result = verify_answer(question)

    st.markdown("### Answer")
    st.markdown(result["answer"])

    st.markdown("### Confidence")
    col1, col2, col3 = st.columns(3)
    col1.metric("Retrieval relevance", f"{result['top_relevance']:.0%}")
    if result["citation_coverage"] is not None:
        col2.metric("Citation coverage", f"{result['citation_coverage']:.0%}")
        col3.metric("Overall confidence", f"{result['confidence']:.0%}")
    else:
        col2.metric("Citation coverage", "n/a")
        col3.metric("Overall confidence", "n/a")

    if result["verifications"]:
        st.markdown("### Citation verification")
        for v in result["verifications"]:
            icon = "✅" if v["supported"] else "❌"
            st.markdown(f"{icon} **[{v['citation']}]** {v['source']} — *{v['heading']}*")
            st.caption(v["claim"])

    with st.expander(f"Retrieved chunks ({len(result['chunks'])})"):
        for i, chunk in enumerate(result["chunks"], start=1):
            st.markdown(f"**[{i}] {chunk['source']} — {chunk['heading']}**")
            st.code(chunk["content"], language="markdown")
