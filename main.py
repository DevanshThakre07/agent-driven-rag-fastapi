from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, List, Optional
import os

from config import ENABLE_DEV_ENDPOINTS, MAX_UPLOAD_MB
from middleware import enforce_rate_limit

app = FastAPI(title="Agent-Driven RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
STATIC_DIR = "static"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class QueryRequest(BaseModel):
    document_id: str
    question: str


class EvalQuestion(BaseModel):
    question: str
    relevant_chunk_ids: List[str]
    relevance_grades: Optional[Dict[str, float]] = None


class EvaluateRequest(BaseModel):
    document_id: str
    questions: List[EvalQuestion]
    hybrid_k: int = 10
    rerank_k: int = 3


def verify_dev_access() -> None:
    if not ENABLE_DEV_ENDPOINTS:
        raise HTTPException(status_code=404, detail="Not found")


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path.startswith("/upload") or request.url.path.startswith("/ask"):
        enforce_rate_limit(request)
    return await call_next(request)


@app.get("/")
def serve_frontend():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "RAG API running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents")
def get_documents():
    try:
        from rag_pipeline import list_documents

        return {"documents": list_documents()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        from rag_pipeline import initialize_vector_store

        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")

        content = await file.read()
        max_bytes = MAX_UPLOAD_MB * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_MB} MB.",
            )

        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(content)

        document_id = initialize_vector_store([file_path])

        return {
            "document_id": document_id,
            "message": f"{file.filename} uploaded and processed",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
def ask(body: QueryRequest):
    try:
        from rag_pipeline import answer_query

        result = answer_query(body.question, body.document_id)

        return {
            "document_id": body.document_id,
            "question": body.question,
            "answer": result["answer"],
            "sources": result["sources"],
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chunks")
def get_chunks(
    document_id: str,
    limit: int = 30,
    _: None = Depends(verify_dev_access),
):
    try:
        from rag_pipeline import document_exists, list_chunks, set_active_document

        if not document_exists(document_id):
            raise HTTPException(status_code=404, detail=f"Document not found: {document_id}")

        set_active_document(document_id)
        return {
            "document_id": document_id,
            "chunks": list_chunks(limit=limit, document_id=document_id),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/evaluate")
def evaluate(
    request: EvaluateRequest,
    _: None = Depends(verify_dev_access),
):
    try:
        from rag_pipeline import document_exists, set_active_document
        from evaluation.run_eval import evaluate_dataset

        if not document_exists(request.document_id):
            raise HTTPException(status_code=404, detail=f"Document not found: {request.document_id}")

        set_active_document(request.document_id)
        dataset = [question.model_dump() for question in request.questions]
        report = evaluate_dataset(
            dataset,
            hybrid_k=request.hybrid_k,
            rerank_k=request.rerank_k,
            document_id=request.document_id,
        )

        return {"document_id": request.document_id, "metrics": report}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
