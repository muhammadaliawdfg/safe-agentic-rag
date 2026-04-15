import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required in .env")
    
    PDF_DIR = os.getenv("PDF_DIR", "./data/raw_pdfs/")
    VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "./vectorstore/faiss_index")
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200