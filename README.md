# Document Chat (local RAG chatbot)

Ask questions about your documents using models served by Ollama.

## Features

- Upload PDF, TXT and Markdown files; delete them from the sidebar
- Search all documents or only the ones you pick
- Streaming answers with the passages they came from
- Follow-up questions and a calculator
- Choose any chat model on your Ollama server
- Download the conversation as Markdown

## Setup

    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env      # set OLLAMA_BASE_URL

The Ollama server needs `qwen2.5:14b` and `imcurie/bge-large-en-v1.5`.

## Run

    python ingest.py              # index sample.pdf (or pass your own files)
    streamlit run ui.py           # web UI at http://localhost:8501
    python app.py                 # terminal chat
    pytest                        # tests (no Ollama needed)

If Langfuse keys are set in `.env`, questions, retrieved text and answers are
sent to Langfuse.

## Files

| File | Purpose |
|---|---|
| `config.py` | Settings |
| `ingest.py` | Files to chunks to vector store |
| `rag.py` | Retrieval and answering |
| `agent.py` | LLM agent and prompt |
| `tools.py` | Safe calculator |
| `memory.py` | Chat history |
| `langfuse_integration.py` | Optional tracing |
| `ui.py`, `app.py` | Web and terminal interfaces |
