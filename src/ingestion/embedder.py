import os
import hashlib
from langchain_community.vectorstores import FAISS

try:
    # prefer LangChain's HuggingFace wrapper when available
    from langchain_community.embeddings import HuggingFaceEmbeddings
    HAS_HUGGINGFACE_EMB = True
except Exception:
    HuggingFaceEmbeddings = None
    HAS_HUGGINGFACE_EMB = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENT_TRANSFORMERS = True
except Exception:
    SentenceTransformer = None
    HAS_SENT_TRANSFORMERS = False


def create_embeddings(api_key: str = None):
    """Return an embeddings object.

    Preference order:
    1. Local `sentence-transformers` model (env var `LOCAL_EMBEDDING_MODEL`, default `all-MiniLM-L6-v2`).
    2. Deterministic `DummyEmbeddings` fallback that uses SHA-256 hashes to produce vectors.

    The `api_key` argument is kept for compatibility but ignored for local embeddings.
    """
    # 1) Try HuggingFaceEmbeddings wrapper from LangChain (uses local models)
    if HAS_HUGGINGFACE_EMB and HuggingFaceEmbeddings is not None:
        model_name = os.getenv('LOCAL_EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        try:
            emb = HuggingFaceEmbeddings(model_name=model_name)
            # quick smoke test
            try:
                emb.embed_documents(["test"])
                print(f"Using HuggingFaceEmbeddings: {model_name}")
                return emb
            except Exception as e:
                print(f"Warning: HuggingFaceEmbeddings failed to embed (model may be unavailable): {e}")
        except Exception as e:
            print(f"Warning: could not initialize HuggingFaceEmbeddings('{model_name}'): {e}")

    # 2) Try sentence-transformers directly
    if HAS_SENT_TRANSFORMERS and SentenceTransformer is not None:
        model_name = os.getenv('LOCAL_EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        try:
            model = SentenceTransformer(model_name)

            class STWrapper:
                def __init__(self, model):
                    self.model = model

                def embed_documents(self, texts):
                    arr = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
                    return arr.tolist()

                def embed_query(self, text):
                    arr = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
                    return arr[0].tolist()

            print(f"Using local SentenceTransformer model: {model_name}")
            return STWrapper(model)
        except Exception as e:
            print(f"Warning: failed to load SentenceTransformer '{model_name}': {e}")

    # Fallback deterministic embeddings
    class DummyEmbeddings:
        def __init__(self, dim: int = 128):
            self.dim = dim

        def _text_to_vector(self, text: str):
            v = []
            i = 0
            while len(v) < self.dim:
                digest = hashlib.sha256((text + str(i)).encode('utf-8')).digest()
                v.extend([b / 255.0 for b in digest])
                i += 1
            return v[: self.dim]

        def embed_documents(self, texts):
            return [self._text_to_vector(t) for t in texts]

        def embed_query(self, text):
            return self._text_to_vector(text)

    print("Using DummyEmbeddings fallback (deterministic hash vectors).")
    return DummyEmbeddings()


class _SimpleDoc:
    def __init__(self, text: str):
        self.page_content = text


def build_faiss(chunks, embeddings, save_path: str):
    """Build a FAISS vectorstore from chunks.

    Accepts either LangChain Document-like objects or plain strings.
    """
    print("Building FAISS index...")

    # If chunks are plain strings, try to use FAISS.from_texts if available
    texts = None
    try:
        # detect if sequence contains plain strings
        if chunks and isinstance(chunks[0], str):
            texts = chunks
    except Exception:
        texts = None

    if texts is not None:
        # prefer `from_texts` if provided by this FAISS wrapper
        if hasattr(FAISS, 'from_texts'):
            vectorstore = FAISS.from_texts(texts, embeddings)
        else:
            # fallback: wrap into simple objects with `page_content`
            docs = [_SimpleDoc(t) for t in texts]
            vectorstore = FAISS.from_documents(docs, embeddings)
    else:
        # assume documents-like objects
        # ensure items expose `page_content`; if they are strings, wrap them
        first = chunks[0] if chunks else None
        if isinstance(first, str):
            docs = [_SimpleDoc(t) for t in chunks]
            vectorstore = FAISS.from_documents(docs, embeddings)
        else:
            vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)
    print(f"FAISS index saved to {save_path}")
    return vectorstore