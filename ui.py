"""Web chat UI: streamlit run ui.py"""
import tempfile
from pathlib import Path

import streamlit as st

import config
from agent import NOT_FOUND
from ingest import SUPPORTED, ingest_file
from memory import get_memory
from rag import (
    delete_document,
    document_counts,
    list_chat_models,
    source_label,
    stream_answer,
)

EXAMPLES = [
    "How long can a non-member of Parliament serve as a Minister?",
    "Who was the first Prime Minister of India?",
    "To whom does the President submit a resignation?",
]

st.set_page_config(page_title="Document Chat", page_icon="📄")

if "turns" not in st.session_state:
    st.session_state.turns = []
    st.session_state.memory = get_memory()


@st.cache_data(ttl=60, show_spinner=False)
def available_models():
    return list_chat_models()


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for label, text in sources:
            st.caption(label)
            st.text(text)


def transcript():
    parts = ["# Document Chat"]
    for turn in st.session_state.turns:
        labels = "; ".join(dict.fromkeys(label for label, _ in turn["sources"]))
        parts.append(f"## {turn['question']}\n\n{turn['answer']}")
        if labels:
            parts.append(f"_Sources: {labels}_")
    return "\n\n".join(parts) + "\n"


def index_uploads(uploads):
    failed = False
    for upload in uploads:
        name = Path(upload.name).name
        try:
            with st.spinner(f"Indexing {name}…"), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "upload"
                path.write_bytes(upload.getvalue())
                ingest_file(path, source_name=name)
        except Exception as e:
            failed = True
            st.error(f"Could not index {name}: {e}")
    if not failed:
        st.rerun()


with st.sidebar:
    new, download = st.columns(2)
    if new.button("New chat", use_container_width=True):
        st.session_state.turns = []
        st.session_state.memory.clear()
        st.rerun()
    download.download_button(
        "Download",
        transcript(),
        file_name="chat.md",
        mime="text/markdown",
        help="Save this chat as Markdown",
        disabled=not st.session_state.turns,
        use_container_width=True,
    )

    st.header("Documents")
    documents = document_counts()
    if not documents:
        st.info("Nothing indexed yet. Add a file below.")
    for name, count in sorted(documents.items()):
        info, remove = st.columns([3, 2], vertical_alignment="center")
        info.text(f"{name}\n{count} chunk{'s' if count != 1 else ''}")
        with remove.popover("Remove", use_container_width=True):
            st.write(f"Remove **{name}** from the index?")
            if st.button("Yes, remove", key=f"delete-{name}", type="primary"):
                delete_document(name)
                st.rerun()

    selected = st.multiselect(
        "Search in", sorted(documents), placeholder="All documents"
    )

    uploads = st.file_uploader(
        "Add files",
        type=[s.lstrip(".") for s in SUPPORTED],
        accept_multiple_files=True,
        help="A file with the same name as an indexed one replaces it.",
    )
    if st.button("Index files", disabled=not uploads, use_container_width=True):
        index_uploads(uploads)

    st.divider()
    try:
        models = available_models()
        st.success("Ollama connected", icon="✅")
    except Exception:
        models = []
        st.error("Ollama is not reachable. Check OLLAMA_BASE_URL in .env.")
    options = models or [config.LLM_MODEL]
    model = st.selectbox(
        "Model",
        options,
        index=options.index(config.LLM_MODEL) if config.LLM_MODEL in options else 0,
    )

st.title("📄 Document Chat")
st.caption("Ask questions and get answers from your documents, with the passages they came from.")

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
                docs, tokens = stream_answer(
                    question, st.session_state.memory.messages, selected, model
                )
            answer = st.write_stream(tokens)
        except Exception as e:
            st.error(f"Could not get an answer: {e}\n\nCheck that Ollama is running at the configured address.")
        else:
            # No sources when nothing was found: they would only mislead.
            sources = [] if NOT_FOUND in answer else [(source_label(d), d.page_content) for d in docs]
            st.session_state.memory.add(question, answer)
            st.session_state.turns.append(
                {"question": question, "answer": answer, "sources": sources}
            )
            # Redraw so that "Download" includes this answer.
            st.rerun()
