"""Terminal chat. For the web UI run: streamlit run ui.py"""
from memory import get_memory
from rag import stream_answer


def main():
    memory = get_memory()
    print("RAG chatbot (type 'exit' to quit, 'clear' to reset the conversation)")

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
        if not query:
            continue

        try:
            _, tokens = stream_answer(query, memory.messages)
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
