from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

import config
from ingest import ingest_pdf
from memory import ChatMemory
from tools import calculator_tool


def test_calculator():
    assert calculator_tool("(12 + 8) * 3") == "60"
    assert calculator_tool("-7 // 2") == "-4"


def test_calculator_rejects_code_and_huge_numbers():
    for bad in ["__import__('os').system('ls')", "open('.env')", "9**9**9", "1/0", "'a'*9"]:
        assert calculator_tool(bad).startswith("Error"), bad


def test_memory_keeps_recent_turns():
    memory = ChatMemory(max_turns=2)
    for i in range(5):
        memory.add(f"q{i}", f"a{i}")
    assert [m.content for m in memory.messages] == ["q3", "a3", "q4", "a4"]


def test_reingesting_does_not_duplicate(tmp_path):
    store = Chroma(
        collection_name="test",
        persist_directory=str(tmp_path),
        embedding_function=DeterministicFakeEmbedding(size=8),
    )
    pdf = config.BASE_DIR / "sample.pdf"
    count = ingest_pdf(pdf, store=store)
    ingest_pdf(pdf, store=store)
    assert len(store.get()["ids"]) == count
