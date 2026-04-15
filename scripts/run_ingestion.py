import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import Config
from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import split_documents
from src.ingestion.embedder import create_embeddings, build_faiss

def main():
    print("=== Week 1: Ingestion Pipeline ===")
    # Load PDFs
    docs = load_pdfs(Config.PDF_DIR)
    print(f"Total pages loaded: {len(docs)}")
    
    # Chunk
    chunks = split_documents(docs, Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
    
    # Embed & Build FAISS
    embeddings = create_embeddings(Config.GEMINI_API_KEY)
    build_faiss(chunks, embeddings, Config.VECTORSTORE_PATH)
    
    print("✅ Ingestion complete. FAISS index ready.")

if __name__ == "__main__":
    main()