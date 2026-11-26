"""All settings in one place. Override any of them in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "imcurie/bge-large-en-v1.5:latest")

VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "vectorstore"))
COLLECTION_NAME = "langchain"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
HISTORY_TURNS = 6
