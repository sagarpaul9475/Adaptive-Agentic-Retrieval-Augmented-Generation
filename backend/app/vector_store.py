import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import get_settings
from .schemas import DocumentInfo, Source


@lru_cache
def get_embedding_model() -> HuggingFaceEmbeddings:
    settings = get_settings()
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


@lru_cache
def get_vector_store() -> Chroma:
    settings = get_settings()
    kwargs = {
        "persist_directory": str(settings.chroma_path),
        "embedding_function": get_embedding_model(),
        "collection_metadata": {"hnsw:space": "cosine"},
    }
    if settings.collection_name:
        kwargs["collection_name"] = settings.collection_name
    return Chroma(**kwargs)


class BM25SearchEngine:
    """In-memory BM25 sparse keyword retriever built from ChromaDB documents."""

    def __init__(self):
        self.documents: list[Document] = []
        self.bm25: BM25Okapi | None = None
        self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        cleaned = re.sub(r"[^\w\s]", " ", text.lower())
        return [word for word in cleaned.split() if len(word) > 1]

    def _build_index(self):
        try:
            store = get_vector_store()
            collection = store._collection
            count = collection.count()
            if count == 0:
                self.documents = []
                self.bm25 = None
                return

            data = collection.get(include=["documents", "metadatas"])
            docs: list[Document] = []
            tokenized_corpus: list[list[str]] = []

            for text, meta in zip(data["documents"], data["metadatas"]):
                clean_text = text.replace("\ufeff", "").strip()
                doc = Document(page_content=clean_text, metadata=meta or {})
                docs.append(doc)
                tokenized_corpus.append(self._tokenize(clean_text))

            if tokenized_corpus:
                self.documents = docs
                self.bm25 = BM25Okapi(tokenized_corpus)
        except Exception:
            self.documents = []
            self.bm25 = None

    def reload(self):
        self._build_index()

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        if not self.bm25 or not self.documents:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        scored_pairs = [(self.documents[i], float(scores[i])) for i in range(len(scores))]
        scored_pairs.sort(key=lambda x: x[1], reverse=True)
        return [(doc, score) for doc, score in scored_pairs[:k] if score > 0]


_BM25_INSTANCE: BM25SearchEngine | None = None


def get_bm25_engine() -> BM25SearchEngine:
    global _BM25_INSTANCE
    if _BM25_INSTANCE is None:
        _BM25_INSTANCE = BM25SearchEngine()
    return _BM25_INSTANCE


def indexed_document_count() -> int:
    try:
        return get_vector_store()._collection.count()
    except Exception:
        return 0


def dense_search(query: str, k: int) -> list[tuple[Document, float]]:
    store = get_vector_store()
    try:
        results = store.similarity_search_with_relevance_scores(query, k=k)
        cleaned: list[tuple[Document, float]] = []
        for doc, score in results:
            doc.page_content = doc.page_content.replace("\ufeff", "").strip()
            score_val = float(score) if score is not None else 0.5
            cleaned.append((doc, score_val))
        return cleaned
    except Exception:
        docs = store.similarity_search(query, k=k)
        return [(doc, 0.5) for doc in docs]


def hybrid_search(query: str, k: int) -> list[tuple[Document, float]]:
    """Hybrid Search using Reciprocal Rank Fusion (RRF) between Dense and BM25."""
    fetch_k = min(k * 2, 20)
    dense_results = dense_search(query, k=fetch_k)
    bm25_results = get_bm25_engine().search(query, k=fetch_k)

    # RRF constant c = 60
    rrf_c = 60.0
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, (doc, _) in enumerate(dense_results):
        key = f"{doc.metadata.get('source', '')}:{doc.page_content[:80]}"
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_c + rank + 1))

    for rank, (doc, _) in enumerate(bm25_results):
        key = f"{doc.metadata.get('source', '')}:{doc.page_content[:80]}"
        if key not in doc_map:
            doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_c + rank + 1))

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:k]
    
    # Normalize top RRF score to 0..1 scale for presentation
    max_rrf = max(scores.values()) if scores else 1.0
    results: list[tuple[Document, float]] = []
    for key in sorted_keys:
        norm_score = round(scores[key] / max_rrf, 3) if max_rrf > 0 else 0.5
        results.append((doc_map[key], norm_score))

    return results


def retrieve_with_scores(
    query: str,
    k: int | None = None,
    search_type: Literal["dense", "hybrid"] = "hybrid",
) -> list[tuple[Document, float]]:
    settings = get_settings()
    limit = k or settings.top_k
    if search_type == "dense":
        return dense_search(query, limit)
    return hybrid_search(query, limit)


def format_context(docs: list[tuple[Document, float | None]]) -> str:
    blocks = []
    seen = set()
    for index, (doc, score) in enumerate(docs, start=1):
        content_hash = doc.page_content[:60]
        if content_hash in seen:
            continue
        seen.add(content_hash)
        source = Path(doc.metadata.get("source", "unknown")).name
        score_text = "unknown" if score is None else f"{score:.3f}"
        blocks.append(
            f"[Source {index}: {source}, relevance={score_text}]\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def to_sources(
    docs: list[tuple[Document, float | None]], search_type: str = "hybrid"
) -> list[Source]:
    sources = []
    seen = set()
    for doc, score in docs:
        content_hash = doc.page_content[:60]
        if content_hash in seen:
            continue
        seen.add(content_hash)
        text = " ".join(doc.page_content.split())
        sources.append(
            Source(
                source=Path(doc.metadata.get("source", "unknown")).name,
                score=score,
                search_type=search_type,
                excerpt=text[:600],
            )
        )
    return sources


def get_indexed_documents_summary() -> list[DocumentInfo]:
    settings = get_settings()
    docs_dir = settings.docs_path
    if not docs_dir.exists():
        return []

    # Count chunks per source from Chroma collection
    source_counts: dict[str, int] = {}
    try:
        coll = get_vector_store()._collection
        data = coll.get(include=["metadatas"])
        for meta in data["metadatas"]:
            if meta and "source" in meta:
                name = Path(meta["source"]).name
                source_counts[name] = source_counts.get(name, 0) + 1
    except Exception:
        pass

    results: list[DocumentInfo] = []
    for file in sorted(docs_dir.glob("*.*")):
        if file.is_file() and file.suffix.lower() in [".txt", ".md", ".json"]:
            size_kb = round(file.stat().st_size / 1024, 2)
            chunks = source_counts.get(file.name, 0)
            results.append(
                DocumentInfo(
                    filename=file.name,
                    size_kb=size_kb,
                    chunks_count=chunks,
                    extension=file.suffix.lower(),
                )
            )
    return results


def reindex_all_documents(chunk_size: int = 1000, chunk_overlap: int = 100) -> int:
    """Reindex all text files from the docs/ directory into ChromaDB."""
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_text_splitters import CharacterTextSplitter

    settings = get_settings()
    docs_path = str(settings.docs_path)

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.*",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
    )
    documents = loader.load()

    # Clean UTF-8 BOM
    for doc in documents:
        doc.page_content = doc.page_content.replace("\ufeff", "").strip()

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)

    persist_dir = str(settings.chroma_path)
    embedding_model = get_embedding_model()

    # Create / overwrite vector store
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Invalidate cached vector store and BM25 engine
    get_vector_store.cache_clear()
    get_bm25_engine().reload()

    return store._collection.count()


def add_document_file(file_path: Path) -> int:
    """Add a newly uploaded document to the vector store and refresh BM25."""
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import CharacterTextSplitter

    loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
    documents = loader.load()
    for doc in documents:
        doc.page_content = doc.page_content.replace("\ufeff", "").strip()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)

    store = get_vector_store()
    store.add_documents(chunks)
    get_bm25_engine().reload()

    return len(chunks)
