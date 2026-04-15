def test_loader_exists():
    from src.ingestion.loader import load_pdfs
    assert callable(load_pdfs)
