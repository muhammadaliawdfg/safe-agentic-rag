try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    HAS_LANGCHAIN = True
except Exception:
    RecursiveCharacterTextSplitter = None
    HAS_LANGCHAIN = False


def _fallback_split_text(text: str, chunk_size: int, chunk_overlap: int):
    chunks = []
    if not text:
        return chunks
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        # advance with overlap
        start = end - chunk_overlap if (end - chunk_overlap) > start else end
    return chunks


def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    """Split a list of documents into text chunks.

    - If LangChain is installed, use RecursiveCharacterTextSplitter for robust splitting.
    - Otherwise, fall back to a simple character-based splitter that returns plain strings.
    """
    if HAS_LANGCHAIN and RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        print(f"Created {len(chunks)} chunks")
        return chunks

    # Fallback: accept docs as either langchain Documents or raw strings
    all_chunks = []
    for doc in docs:
        # try common attributes from langchain Document
        text = None
        if hasattr(doc, 'page_content'):
            text = getattr(doc, 'page_content')
        elif hasattr(doc, 'text'):
            text = getattr(doc, 'text')
        else:
            text = str(doc)

        for c in _fallback_split_text(text, chunk_size, chunk_overlap):
            all_chunks.append(c)

    print(f"Created {len(all_chunks)} chunks (fallback)")
    return all_chunks
