"""Web chat UI: streamlit run ui.py"""
import tempfile
from collections import Counter
from pathlib import Path

import streamlit as st

import config
from ingest import ingest_pdf
from memory import get_memory
from rag import get_vectorstore, stream_answer

EXAMPLES = [
    "How long can a non-member of Parliament serve as a Minister?",
    "Who was the first Prime Minister of India?",
    "To whom does the President submit a resignation?",
]

st.set_page_config(page_title="Document Chat", page_icon="📄")

if "turns" not in st.session_state:
    st.session_state.turns = []
    st.session_state.memory = get_memory()


def indexed_documents():
    metadata = get_vectorstore().get(include=["metadatas"])["metadatas"]
    return Counter(m.get("source", "unknown") for m in metadata)


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for name, page, text in sources:
            st.markdown(f"**Page {page}**")
            st.caption(name)
            st.text(text)


with st.sidebar:
    st.header("Documents")
    documents = indexed_documents()
    if documents:
        for name, count in sorted(documents.items()):
            st.text(f"{name} · {count} chunks")
    else:
        st.info("Nothing indexed yet. Add a PDF below.")

    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index files", disabled=not uploads, use_container_width=True):
        failed = False
        for upload in uploads:
            name = Path(upload.name).name
            try:
                with st.spinner(f"Indexing {name}…"), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "upload.pdf"
                    path.write_bytes(upload.getvalue())
                    ingest_pdf(path, source_name=name)
            except Exception as e:
                failed = True
                st.error(f"Could not index {name}: {e}")
        if not failed:
            st.rerun()

    st.divider()
    if st.button("New chat", use_container_width=True):
        st.session_state.turns = []
        st.session_state.memory.clear()
        st.rerun()
    st.caption(f"Model: {config.LLM_MODEL}")

st.title("📄 Document Chat")
st.caption("Ask questions and get answers from your PDFs, with the pages they came from.")

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        show_sources(turn["sources"])

question = st.chat_input("Ask about your documents")

if not st.session_state.turns and not question:
    placeholder = st.empty()
    if "sample.pdf" in documents:
        with placeholder.container():
            st.write("Try one of these:")
            for example in EXAMPLES:
                if st.button(example):
                    question = example
        if question:
            placeholder.empty()

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents…"):
                docs, tokens = stream_answer(question, st.session_state.memory.messages)
            answer = st.write_stream(tokens)
            sources = [
                (d.metadata.get("source", "unknown"), d.metadata.get("page", 0) + 1, d.page_content)
                for d in docs
            ]
            show_sources(sources)
            st.session_state.memory.add(question, answer)
            st.session_state.turns.append(
                {"question": question, "answer": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Could not get an answer: {e}\n\nCheck that Ollama is running at the configured address.")
