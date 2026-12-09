
import hashlib
import logging
import os
import re
import uuid
from io import BytesIO
from pathlib import Path

from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import ensure_data_directory, get_settings
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

ALLOWED = {".pdf", ".docx", ".txt", ".md"}


def sanitize_filename(filename: str) -> str:
    """
    Remove directory traversal and unsafe filename characters.
    """
    filename = filename.replace("\\", "/")
    filename = Path(filename).name.strip()

    filename = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        filename
    )

    filename = filename.strip(" .")

    if not filename:
        raise ValueError("Invalid document filename.")

    return filename


def generate_document_id(filename: str) -> str:
    """
    Generate a stable ID for a filename.
    Uploading the same filename updates its indexed content.
    """
    normalized = filename.casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:24]


def extract_file(
    filename: str,
    raw: bytes
) -> list[Document]:

    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED:
        raise ValueError(
            "Supported formats: PDF, DOCX, TXT, MD."
        )

    if not raw:
        raise ValueError("Uploaded document is empty.")

    if suffix == ".pdf":

        reader = PdfReader(BytesIO(raw))

        docs = [
            Document(
                page_content=page.extract_text() or "",
                metadata={
                    "source": filename,
                    "page": index + 1
                }
            )
            for index, page in enumerate(reader.pages)
        ]

    elif suffix == ".docx":

        doc = WordDocument(BytesIO(raw))

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        )

        # Include text from DOCX tables as well.
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                )

                if row_text.strip():
                    text += "\n" + row_text

        docs = [
            Document(
                page_content=text,
                metadata={
                    "source": filename
                }
            )
        ]

    else:

        docs = [
            Document(
                page_content=raw.decode(
                    "utf-8",
                    errors="replace"
                ),
                metadata={
                    "source": filename
                }
            )
        ]

    docs = [
        document
        for document in docs
        if document.page_content.strip()
    ]

    if not docs:
        raise ValueError(
            "No readable text found in the uploaded file."
        )

    return docs


def save_original_document(
    filename: str,
    raw: bytes
) -> Path:
    """
    Save the original uploaded file in the documents directory.
    Uses an atomic replacement to avoid partially written files.
    """

    settings = get_settings()
    ensure_data_directory(settings)

    document_path = (
        Path(settings.documents_path) / filename
    )

    temporary_path = document_path.with_name(
        f".{document_path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary_path.write_bytes(raw)
        os.replace(temporary_path, document_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return document_path


def ingest_file(
    filename: str,
    raw: bytes
) -> dict:
    """
    Save the original document and index its chunks in ChromaDB.

    Re-uploading the same filename updates its chunks.
    """

    settings = get_settings()
    ensure_data_directory(settings)
    logger.info("Document ingestion started")

    # 1. Sanitize and validate filename.
    filename = sanitize_filename(filename)

    if Path(filename).suffix.lower() not in ALLOWED:
        raise ValueError(
            "Supported formats: PDF, DOCX, TXT, MD."
        )

    # 2. Extract document content.
    documents = extract_file(filename, raw)
    logger.info("Extracted %d document section(s)", len(documents))

    # 3. Generate document identifiers.
    document_id = generate_document_id(filename)

    document_hash = hashlib.sha256(
        raw
    ).hexdigest()

    # 4. Split extracted text into chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            "No text chunks were generated from the document."
        )
    logger.info("Split document into %d chunk(s)", len(chunks))

    # 5. Save original document.
    document_path = save_original_document(
        filename,
        raw
    )
    logger.info("Saved source document to %s", document_path)

    # 6. Prepare chunk metadata and stable chunk IDs.
    chunk_ids = []

    for index, chunk in enumerate(chunks):

        chunk.metadata.update({
            "document_id": document_id,
            "document_hash": document_hash,
            "source": filename,
            "filename": filename,
            "file_path": str(document_path),
            "chunk_index": index,
        })

        chunk_id = hashlib.sha256(
            f"{document_id}:{document_hash}:{index}".encode(
                "utf-8"
            )
        ).hexdigest()

        chunk_ids.append(chunk_id)

    # 7. Store chunks in persistent ChromaDB.
    vector_store = get_vector_store()
    logger.info("Updating vector index for document %s", document_id)

    # Read existing chunks for this document.
    existing = vector_store.get(
        where={
            "document_id": document_id
        }
    )

    existing_ids = set(
        existing.get("ids", [])
    )

    new_ids = set(chunk_ids)

    # Add/upsert the new chunks first.
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    # Delete obsolete chunks after successful indexing.
    obsolete_ids = list(
        existing_ids - new_ids
    )

    if obsolete_ids:
        vector_store.delete(
            ids=obsolete_ids
        )
    logger.info(
        "Document ingestion completed; indexed=%d removed=%d",
        len(chunks),
        len(obsolete_ids),
    )

    return {
        "success": True,
        "document_id": document_id,
        "filename": filename,
        "document_path": str(document_path),
        "document_hash": document_hash,
        "source_sections": len(documents),
        "chunks_indexed": len(chunks),
        "chunks_removed": len(obsolete_ids),
        "storage": {
            "original_document": settings.documents_path,
            "chunk_database": settings.chroma_path
        }
    }


def retrieve_context(
    question: str
) -> tuple[str, list[dict]]:
    """
    Retrieve the most relevant document chunks.
    """

    settings = get_settings()
    vector_store = get_vector_store()

    logger.info("Searching vector index with top_k=%d", settings.retrieval_k)
    docs = vector_store.similarity_search(
        question,
        k=settings.retrieval_k
    )

    if not docs:
        logger.info("Vector search returned no matches")
        return "", []

    context = []
    sources = []

    for doc in docs:

        context.append(doc.page_content)

        source = {
            "document_id": doc.metadata.get(
                "document_id",
                ""
            ),
            "filename": doc.metadata.get(
                "filename",
                doc.metadata.get("source", "unknown")
            ),
            "file_path": doc.metadata.get(
                "file_path",
                ""
            ),
            "chunk_index": doc.metadata.get(
                "chunk_index"
            )
        }

        if doc.metadata.get("page") is not None:
            source["page"] = doc.metadata["page"]

        if source not in sources:
            sources.append(source)

    logger.info("Vector search returned %d source(s)", len(sources))
    return "\n\n---\n\n".join(context), sources
