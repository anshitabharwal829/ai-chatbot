"""Retrieval-augmented answering."""
from collections import Counter
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_ollama import OllamaEmbeddings
from ollama import Client

import config
from agent import create_agent, get_llm
from langfuse_integration import get_callbacks


@lru_cache(maxsize=1)
def get_vectorstore():
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.VECTORSTORE_DIR,
        embedding_function=OllamaEmbeddings(
            model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
        ),
    )


def list_chat_models():
    """Chat models on the Ollama server (embedding and reranker models left out)."""
    names = [m.model for m in Client(host=config.OLLAMA_BASE_URL, timeout=5).list().models]
    return sorted(n for n in names if not any(k in n.lower() for k in ("embed", "bge", "rerank")))


def document_counts(store=None):
    """Map each indexed file name to its number of chunks."""
    metadata = (store or get_vectorstore()).get(include=["metadatas"])["metadatas"]
    return Counter(m.get("source", "unknown") for m in metadata)


def delete_document(source, store=None):
    store = store or get_vectorstore()
    ids = store.get(where={"source": source})["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def standalone_question(question, history, model=None):
    """Turn a follow-up ("add 5 to it") into a question that makes sense on its own."""
    if not history:
        return question
    transcript = "\n".join(f"{m.type}: {m.content}" for m in history[-4:])
    reply = get_llm(model).invoke(
        "Rewrite the last question so it makes sense without the conversation. "
        "Replace words like it, that or he with what they refer to, including any "
        "numbers from earlier answers. Keep the user's language. "
        "Reply with the question only.\n\n"
        f"Conversation:\n{transcript}\n\nLast question: {question}"
    )
    return reply.content.strip() or question


def retrieve(query, sources=None, store=None):
    """Find the closest chunks, optionally only within the named files."""
    where = {"source": {"$in": list(sources)}} if sources else None
    return (store or get_vectorstore()).similarity_search(query, k=config.TOP_K, filter=where)


def source_label(doc):
    name = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page")
    return name if page is None else f"{name}, page {page + 1}"


def format_context(docs):
    return "\n\n".join(
        f"[{source_label(d)}]\n{d.page_content}" for d in docs
    ) or "(no documents have been indexed)"


def stream_answer(question, history=(), sources=None, model=None):
    """Return (source_documents, iterator of answer text pieces)."""
    # The agent gets a self-contained question instead of the raw history:
    # qwen2.5 drifts into other languages when given history plus a tool.
    query = standalone_question(question, list(history), model)
    docs = retrieve(query, sources)
    agent = create_agent(format_context(docs), model)

    def tokens():
        stream = agent.stream(
            {"messages": [HumanMessage(query)]},
            config={"callbacks": get_callbacks(), "recursion_limit": 10},
            stream_mode="messages",
        )
        for chunk, _ in stream:
            if isinstance(chunk, AIMessageChunk) and chunk.text:
                yield str(chunk.text)

    return docs, tokens()


def ask_question(query, history=()):
    _, tokens = stream_answer(query, history)
    return "".join(tokens)
