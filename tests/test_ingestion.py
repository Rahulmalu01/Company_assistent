from pathlib import Path
from app.services.ingestion import ingest_file, retrieve_context

def test_document_ingestion():
    documents_dir = Path("documents")
    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt",
        ".md"
    }
    test_files = [
        file
        for file in documents_dir.glob("*")
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]
    if not test_files:
        print(
            "No test document found. "
            "Add a PDF, DOCX, TXT, or MD file to documents/."
        )
        return
    test_file = test_files[0]
    result = ingest_file(
        filename=test_file.name,
        raw=test_file.read_bytes()
    )
    print("\nINGESTION RESULT")
    print(result)
    context, sources = retrieve_context("What information is available in this document?")
    print("\nRETRIEVED CONTEXT")
    print(context)
    print("\nDOCUMENT SOURCES")
    print(sources)
    assert result["success"] is True
    assert result["chunks_indexed"] > 0

if __name__ == "__main__":
    test_document_ingestion()
