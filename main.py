# ==========================================
# FASTAPI BACKEND — Qwen RAG Assistant
# ==========================================

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from rag_core import (
    process_pdf,
    retrieve_documents,
    generate_answer,
    list_all_documents,
    delete_document,
    check_health
)

# ==========================================
# APP SETUP
# ==========================================

app = FastAPI(
    title="Qwen RAG Assistant API",
    description="FastAPI backend for the Qwen Advanced RAG chatbot",
    version="1.0.0"
)

# Allow all origins (Android app on local Wi-Fi)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# SCHEMAS
# ==========================================

class ChatRequest(BaseModel):
    question: str
    active_hashes: Optional[list[str]] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]


class UploadResponse(BaseModel):
    processed: list[dict]
    total_chunks: int
    errors: list[dict]


# ==========================================
# ENDPOINT: HEALTH CHECK
# ==========================================

@app.get("/health")
async def health():
    """Check backend, Ollama, and ChromaDB status."""
    return check_health()


# ==========================================
# ENDPOINT: LIST DOCUMENTS
# ==========================================

@app.get("/documents")
async def get_documents():
    """List all uploaded PDFs stored in ChromaDB."""
    try:
        docs = list_all_documents()
        return {"documents": docs, "total": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================
# ENDPOINT: UPLOAD PDFs
# ==========================================

@app.post("/upload", response_model=UploadResponse)
async def upload_pdfs(files: list[UploadFile] = File(...)):
    """
    Upload multiple PDF files.
    - Extracts text per page
    - Splits into chunks (1000 chars, 150 overlap)
    - Generates Nomic embeddings
    - Stores in ChromaDB with page metadata
    """
    processed = []
    errors = []
    total_chunks = 0

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            errors.append({
                "filename": file.filename,
                "error": "Not a PDF file"
            })
            continue

        try:
            file_bytes = await file.read()
            result = process_pdf(file_bytes, file.filename)
            processed.append(result)
            total_chunks += result.get("chunks", 0)
        except Exception as e:
            errors.append({
                "filename": file.filename,
                "error": str(e)
            })

    return UploadResponse(
        processed=processed,
        total_chunks=total_chunks,
        errors=errors
    )


# ==========================================
# ENDPOINT: CHAT
# ==========================================

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Answer a question using RAG:
    1. Embed question
    2. Query ChromaDB for relevant chunks
    3. Send context to Qwen via Ollama
    4. Return answer + sources (filename, page, text, distance)
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        sources = retrieve_documents(
            request.question,
            request.active_hashes
        )
        answer = generate_answer(request.question, sources)
        return ChatResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================
# ENDPOINT: DELETE DOCUMENT
# ==========================================

@app.delete("/documents/{document_id}")
async def delete_doc(document_id: str):
    """Delete a PDF and all its vectors from ChromaDB by hash ID."""
    try:
        result = delete_document(document_id)
        if not result["deleted"]:
            raise HTTPException(status_code=404, detail=result["reason"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",   # Listens on all interfaces — accessible over Wi-Fi
        port=8000,
        reload=False
    )
