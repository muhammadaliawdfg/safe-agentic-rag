"""Simple RAG pipeline orchestration (placeholder)."""
from .retriever import retrieve
from .generator import generate

def answer(query: str):
    docs = retrieve(query)
    return generate(query, docs)
