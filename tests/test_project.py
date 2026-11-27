import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

import config
from ingest import ingest_file
from memory import ChatMemory
from rag import delete_document, document_counts, retrieve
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


@pytest.fixture
def store(tmp_path):
    return Chroma(
        collection_name="test",
        persist_directory=str(tmp_path / "db"),
        embedding_function=DeterministicFakeEmbedding(size=8),
    )


def test_reingesting_does_not_duplicate(store):
    pdf = config.BASE_DIR / "sample.pdf"
    count = ingest_file(pdf, store=store)
    ingest_file(pdf, store=store)
    assert document_counts(store) == {"sample.pdf": count}


def test_text_files_filtering_and_deleting(store, tmp_path):
    for name in ("a.txt", "b.md"):
        (tmp_path / name).write_text(f"notes in {name}")
        ingest_file(tmp_path / name, store=store)
    assert [d.metadata["source"] for d in retrieve("notes", ["b.md"], store)] == ["b.md"]
    assert delete_document("a.txt", store) == 1
    assert document_counts(store) == {"b.md": 1}


def test_unsupported_file_is_rejected(store, tmp_path):
    (tmp_path / "x.exe").write_text("no")
    with pytest.raises(ValueError):
        ingest_file(tmp_path / "x.exe", store=store)
