# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Local document ingestion, persistent knowledge bases, and cited retrieval."""

from literesident.retrieval.documents import (
    SUPPORTED_FORMATS,
    DocumentError,
    DocumentTooLargeError,
    InvalidLinkError,
    UnsupportedDocumentError,
    chunk_text,
    extract_document,
    fetch_link,
    validate_public_url,
)
from literesident.retrieval.evidence import Evidence, build_evidence
from literesident.retrieval.store import (
    KnowledgeBaseExistsError,
    KnowledgeBaseNotFoundError,
    KnowledgeError,
    KnowledgeLimitError,
    KnowledgeStore,
    RetrievedChunk,
    SourceNotFoundError,
)

__all__ = [
    "DocumentError",
    "DocumentTooLargeError",
    "Evidence",
    "InvalidLinkError",
    "KnowledgeBaseExistsError",
    "KnowledgeBaseNotFoundError",
    "KnowledgeError",
    "KnowledgeLimitError",
    "KnowledgeStore",
    "RetrievedChunk",
    "SUPPORTED_FORMATS",
    "SourceNotFoundError",
    "UnsupportedDocumentError",
    "build_evidence",
    "chunk_text",
    "extract_document",
    "fetch_link",
    "validate_public_url",
]
