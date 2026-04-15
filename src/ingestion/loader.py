import glob
import os
from langchain_community.document_loaders import PyPDFLoader

def load_pdfs(directory: str):
    pdf_files = glob.glob(os.path.join(directory, "*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {directory}")
    
    docs = []
    for pdf in pdf_files:
        try:
            loader = PyPDFLoader(pdf)
            docs.extend(loader.load())
            print(f"Loaded: {os.path.basename(pdf)}")
        except Exception as e:
            print(f"Error loading {pdf}: {e}")
            continue
    return docs