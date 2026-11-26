"""Retrieval-augmented answering."""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_ollama import OllamaEmbeddings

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


def search_query(question, history):
    """Turn a follow-up ("when was he appointed?") into a standalone search query."""
    if not history:
        return question
    transcript = "\n".join(f"{m.type}: {m.content}" for m in history[-4:])
    reply = get_llm().invoke(
        "Rewrite the last question so it makes sense without the conversation. "
        "Reply with the question only.\n\n"
        f"Conversation:\n{transcript}\n\nLast question: {question}"
    )
    return reply.content.strip() or question


def retrieve(query):
    return get_vectorstore().similarity_search(query, k=config.TOP_K)


def format_context(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source', '?')}, page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    ) or "(no documents have been indexed)"


def stream_answer(question, history=()):
    """Return (source_documents, iterator of answer text pieces)."""
    history = list(history)
    docs = retrieve(search_query(question, history))
    agent = create_agent(format_context(docs))

    def tokens():
        stream = agent.stream(
            {"messages": history + [HumanMessage(question)]},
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
