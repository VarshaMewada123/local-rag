# app_streamlit.py
import streamlit as st
import os
from ingest import ingest_file
from qa import retrieve, generate_answer
from pathlib import Path

st.title("GPT Assistant")

# File upload
uploaded = st.file_uploader("Upload files (pdf, docx, txt)", accept_multiple_files=True)
if uploaded:
    save_dir = Path("data")
    for u in uploaded:
        fp = save_dir / u.name
        with open(fp, "wb") as f:
            f.write(u.getbuffer())
        st.write("Saved", u.name)
        ingest_file(str(fp))
    st.success("Files ingested!")

# Ask question
q = st.text_input("Ask a question about uploaded documents")
if st.button("Get Answer") and q:
    with st.spinner("Retrieving..."):
        docs = retrieve(q, top_k=4)
    st.subheader("Retrieved snippets")
    for d,m,s in docs:
        st.write(f"Source: {m['source']} chunk: {m['chunk_id']} score:{s}")
        st.write(d)
    with st.spinner("Generating answer..."):
        ans = generate_answer(q, docs)
    st.subheader("Answer")
    st.write(ans)
