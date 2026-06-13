from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import json
import os
import pickle
import uuid
from datetime import datetime, timezone

import google.genai as genai
from rank_bm25 import BM25Okapi

from config import RERANK_SCORE_THRESHOLD

model_id = "gemini-2.5-flash-lite"
STORAGE_DIR = "storage"
_reranker = None
_active_document_id = None
_index_cache = {}


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def get_client():
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("GOOGLE_API_KEY not set")
    return genai.Client(api_key=key)


def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


class DocumentIndex:
    def __init__(self, document_id, vector_store=None, chunks_list=None, source_files=None):
        self.document_id = document_id
        self.vector_store = vector_store
        self.chunks_list = chunks_list or []
        self.source_files = source_files or []
        self.bm25 = None
        if self.chunks_list:
            self._build_bm25()

    def _build_bm25(self):
        tokenized_corpus = [doc.page_content.split() for doc in self.chunks_list]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_files(cls, document_id, file_paths):
        documents = []

        for file in file_paths:
            loader = PyPDFLoader(file)
            docs = loader.load()

            for i, doc in enumerate(docs):
                doc.metadata["source"] = file
                doc.metadata["page"] = i + 1
                doc.metadata["document_id"] = document_id

            documents.extend(docs)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=300,
        )
        chunks = splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"chunk_{i}"
            chunk.metadata["document_id"] = document_id

        vector_store = FAISS.from_documents(chunks, get_embedding_model())
        return cls(
            document_id=document_id,
            vector_store=vector_store,
            chunks_list=chunks,
            source_files=list(file_paths),
        )

    def save(self, base_dir=STORAGE_DIR):
        doc_dir = os.path.join(base_dir, self.document_id)
        os.makedirs(doc_dir, exist_ok=True)

        faiss_dir = os.path.join(doc_dir, "faiss")
        self.vector_store.save_local(faiss_dir)

        with open(os.path.join(doc_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks_list, f)

        meta = {
            "document_id": self.document_id,
            "source_files": self.source_files,
            "chunk_count": len(self.chunks_list),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(doc_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, document_id, base_dir=STORAGE_DIR):
        doc_dir = os.path.join(base_dir, document_id)
        if not os.path.isdir(doc_dir):
            raise FileNotFoundError(f"Document index not found: {document_id}")

        faiss_dir = os.path.join(doc_dir, "faiss")
        vector_store = FAISS.load_local(
            faiss_dir,
            get_embedding_model(),
            allow_dangerous_deserialization=True,
        )

        with open(os.path.join(doc_dir, "chunks.pkl"), "rb") as f:
            chunks_list = pickle.load(f)

        meta_path = os.path.join(doc_dir, "meta.json")
        source_files = []
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                source_files = json.load(f).get("source_files", [])

        return cls(
            document_id=document_id,
            vector_store=vector_store,
            chunks_list=chunks_list,
            source_files=source_files,
        )

    def faiss_search(self, query, k=5):
        return self.vector_store.similarity_search(query, k=k)

    def bm25_search(self, query, k=5):
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:k]

        return [self.chunks_list[i] for i in top_indices]

    def hybrid_search(self, query, k=5):
        faiss_docs = self.faiss_search(query, k=k)
        bm25_docs = self.bm25_search(query, k=k)

        combined = faiss_docs + bm25_docs
        seen = set()
        unique_docs = []

        for doc in combined:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_docs.append(doc)

        return unique_docs[:k]

    def list_chunks(self, limit=20):
        results = []
        for doc in self.chunks_list[:limit]:
            preview = doc.page_content[:120].replace("\n", " ")
            results.append({
                "chunk_id": doc.metadata.get("chunk_id"),
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "preview": preview,
            })
        return results


def _document_dir(document_id, base_dir=STORAGE_DIR):
    return os.path.join(base_dir, document_id)


def document_exists(document_id, base_dir=STORAGE_DIR):
    return os.path.isdir(_document_dir(document_id, base_dir))


def set_active_document(document_id):
    global _active_document_id
    _active_document_id = document_id


def get_active_document_id():
    return _active_document_id


def _resolve_document_id(document_id=None):
    doc_id = document_id or _active_document_id
    if not doc_id:
        raise ValueError("document_id is required")
    return doc_id


def get_document_index(document_id):
    if document_id in _index_cache:
        return _index_cache[document_id]

    index = DocumentIndex.load(document_id)
    _index_cache[document_id] = index
    return index


def initialize_vector_store(file_paths, document_id=None):
    """Build, persist, and cache an index. Returns the document_id."""
    os.makedirs(STORAGE_DIR, exist_ok=True)

    doc_id = document_id or str(uuid.uuid4())
    index = DocumentIndex.from_files(doc_id, file_paths)
    index.save()
    _index_cache[doc_id] = index
    set_active_document(doc_id)
    return doc_id


def list_documents():
    if not os.path.isdir(STORAGE_DIR):
        return []

    documents = []
    for name in sorted(os.listdir(STORAGE_DIR)):
        meta_path = os.path.join(STORAGE_DIR, name, "meta.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        documents.append(meta)
    return documents


def get_chunk_id(doc):
    return doc.metadata.get("chunk_id")


def faiss_search(query, k=5, document_id=None):
    index = get_document_index(_resolve_document_id(document_id))
    return index.faiss_search(query, k=k)


def bm25_search(query, k=5, document_id=None):
    index = get_document_index(_resolve_document_id(document_id))
    return index.bm25_search(query, k=k)


def hybrid_search(query, k=5, document_id=None):
    index = get_document_index(_resolve_document_id(document_id))
    return index.hybrid_search(query, k=k)


def list_chunks(limit=20, document_id=None):
    index = get_document_index(_resolve_document_id(document_id))
    return index.list_chunks(limit=limit)


def format_context(docs):
    context = ""
    sources = []

    for doc in docs:
        context += doc.page_content + "\n\n"
        sources.append(f"{doc.metadata['source']} (page: {doc.metadata['page']})")

    return context, list(set(sources))


def generate_answer(query, context):
    prompt = f"""
    You are a helpful document assistant.

    Answer the question using ONLY the context below.
    If the context does not contain enough information, reply exactly with:
    "I could not find this information in the uploaded document."

    Do not use outside knowledge.
    Be concise and accurate.
    Mention relevant details from the context when available.

    Context:
    {context}

    Question:
    {query}
    """
    client = get_client()
    response = client.models.generate_content(
        model=model_id,
        contents=prompt,
    )
    return response.text


def rerank(query, docs, top_k=3, min_score=None):
    if not docs:
        return [], []

    pairs = [(query, doc.page_content) for doc in docs]
    scores = get_reranker().predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    threshold = RERANK_SCORE_THRESHOLD if min_score is None else min_score
    filtered = [(doc, score) for doc, score in ranked if score >= threshold]
    top_pairs = filtered[:top_k]

    top_docs = [doc for doc, score in top_pairs]
    top_scores = [float(score) for doc, score in top_pairs]
    return top_docs, top_scores


NOT_FOUND_ANSWER = (
    "I could not find relevant information in the uploaded document for this question."
)


def answer_query(query: str, document_id: str):
    if not document_exists(document_id):
        raise FileNotFoundError(f"Document not found: {document_id}")

    index = get_document_index(document_id)
    set_active_document(document_id)

    docs = index.hybrid_search(query, k=10)
    docs, scores = rerank(query, docs, top_k=3)

    if not docs:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    context, sources = format_context(docs)
    answer = generate_answer(query, context)

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_scores": scores,
    }
