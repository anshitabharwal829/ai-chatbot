"""Terminal chat. For the web UI run: streamlit run ui.py"""
from memory import get_memory
from rag import document_counts, source_label, stream_answer


def main():
    memory = get_memory()
    last_docs = []
    print("RAG chatbot (commands: docs, sources, clear, exit)")

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in ("exit", "quit"):
            break
        if query.lower() == "clear":
            memory.clear()
            print("Conversation cleared.")
            continue
        if query.lower() == "docs":
            for name, count in sorted(document_counts().items()):
                print(f"  {name} ({count} chunks)")
            continue
        if query.lower() == "sources":
            for label in dict.fromkeys(source_label(d) for d in last_docs):
                print(f"  {label}")
            continue
        if not query:
            continue

        try:
            last_docs, tokens = stream_answer(query, memory.messages)
            print("Bot: ", end="", flush=True)
            answer = ""
            for token in tokens:
                answer += token
                print(token, end="", flush=True)
            print()
            memory.add(query, answer)
        except Exception as e:
            print(f"\nError: {e}\nIs Ollama reachable? Check OLLAMA_BASE_URL in .env.")


if __name__ == "__main__":
    main()
