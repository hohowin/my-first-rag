"""List, resolve and delete indexed Documents (US-011)."""

from rag.core.models import (
    MIN_PREFIX,
    AmbiguousDocumentError,
    Document,
    DocumentNotFoundError,
)
from rag.core.ports import VectorStorePort


def resolve_doc_id(store: VectorStorePort, ref: str) -> Document:
    """The Document for a full doc_id, or for a unique prefix of MIN_PREFIX+ characters."""
    ref = ref.strip().lower()
    if len(ref) == 64:
        if doc := store.get_doc(ref):
            return doc
        raise DocumentNotFoundError(f"Document not found: {ref}")
    if len(ref) < MIN_PREFIX:
        raise DocumentNotFoundError(
            f"Document not found: {ref} (use at least {MIN_PREFIX} characters of the doc_id)"
        )
    matches = [d for d in store.list_docs() if d.doc_id.startswith(ref)]
    if not matches:
        raise DocumentNotFoundError(f"Document not found: {ref}")
    if len(matches) > 1:
        raise AmbiguousDocumentError(
            f"'{ref}' matches {len(matches)} documents; give more characters of the doc_id"
        )
    return matches[0]


class LibraryService:
    def __init__(self, store: VectorStorePort) -> None:
        self._store = store

    def list(self) -> list[Document]:
        return sorted(self._store.list_docs(), key=lambda d: (d.filename, d.doc_id))

    def delete(self, ref: str) -> Document:
        """Remove every chunk of the referenced Document and return what was removed."""
        doc = resolve_doc_id(self._store, ref)
        self._store.delete_doc(doc.doc_id)
        return doc
