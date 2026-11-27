# ==========================================
# RAG CORE — Extracted from app.py
# Pure Python, no Streamlit dependencies
# ==========================================

import hashlib
import requests
import chromadb

from pypdf import PdfReader
from io import BytesIO


# ==========================================
# CONFIGURATION
# ==========================================

CHAT_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text"

OLLAMA_URL = "http://localhost:11434"

CHROMA_PATH = "../chroma_db"           # Reuses existing DB
COLLECTION_NAME = "qwen_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TOP_K = 5


# ==========================================
# CHROMADB SINGLETON
# ==========================================

_chroma_collection = None


def get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_or_create_collection(
            name=COLLECTION_NAME
        )
    return _chroma_collection


# ==========================================
# EMBEDDINGS
# ==========================================

def get_embeddings(texts: list[str]) -> list:
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=120
    )
    response.raise_for_status()
    return response.json()["embeddings"]


# ==========================================
# PDF HASH
# ==========================================

def calculate_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_pdf(file_bytes: bytes) -> list[dict]:
    reader = PdfReader(BytesIO(file_bytes))
    extracted_data = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        chunks = split_text(text)
        for chunk_index, chunk in enumerate(chunks):
            extracted_data.append({
                "text": chunk,
                "page": page_number,
                "chunk_index": chunk_index
            })
    return extracted_data


# ==========================================
# PROCESS A SINGLE PDF — returns chunk count
# ==========================================

def process_pdf(file_bytes: bytes, filename: str) -> dict:
    collection = get_collection()
    file_hash = calculate_hash(file_bytes)

    # Remove old chunks for this exact file
    existing = collection.get(where={"source_hash": file_hash})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    extracted_data = extract_pdf(file_bytes)
    if not extracted_data:
        return {
            "hash": file_hash,
            "filename": filename,
            "chunks": 0,
            "warning": "No extractable text found"
        }

    documents = []
    metadatas = []
    ids = []

    for index, item in enumerate(extracted_data):
        documents.append(item["text"])
        metadatas.append({
            "source": filename,
            "source_hash": file_hash,
            "page": item["page"],
            "chunk_index": item["chunk_index"]
        })
        ids.append(f"{file_hash}_{index}")

    # Batch embedding
    batch_size = 32
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i + batch_size]
        batch_meta = metadatas[i:i + batch_size]
        batch_ids = ids[i:i + batch_size]
        embeddings = get_embeddings(batch_docs)
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=embeddings
        )

    return {
        "hash": file_hash,
        "filename": filename,
        "chunks": len(documents)
    }


# ==========================================
# RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(question: str, active_hashes: list[str]) -> list[dict]:
    collection = get_collection()
    query_embedding = get_embeddings([question])[0]

    where_filter = (
        {"source_hash": {"$in": active_hashes}}
        if len(active_hashes) > 1
        else {"source_hash": active_hashes[0]}
    ) if active_hashes else {}

    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": TOP_K,
        "include": ["documents", "metadatas", "distances"]
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    results = collection.query(**query_kwargs)

    sources = []
    retrieved_docs = results.get("documents", [[]])[0]
    retrieved_metadata = results.get("metadatas", [[]])[0]
    retrieved_distances = results.get("distances", [[]])[0]

    for text, metadata, distance in zip(
        retrieved_docs, retrieved_metadata, retrieved_distances
    ):
        sources.append({
            "text": text,
            "filename": metadata.get("source", "Unknown"),
            "page": metadata.get("page", 0),
            "distance": float(distance)
        })

    return sources


# ==========================================
# GENERATE ANSWER VIA QWEN
# ==========================================

def generate_answer(question: str, sources: list[dict]) -> str:
    if not sources:
        return "No relevant information was found in the uploaded PDFs."

    context_parts = []
    for doc in sources:
        context_parts.append(
            f"Source: {doc['filename']}\n"
            f"Page: {doc['page']}\n\n"
            f"Content:\n{doc['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are an intelligent PDF assistant.

Answer the user's question using ONLY the information provided in the context.

Rules:
1. Do not invent information.
2. If the answer is unavailable, say: "This information is not available in the uploaded documents."
3. Give clear and simple answers.
4. When possible, mention the source PDF and page number.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False
        },
        timeout=180
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


# ==========================================
# LIST ALL DOCUMENTS IN CHROMADB
# ==========================================

def list_all_documents() -> list[dict]:
    collection = get_collection()
    all_items = collection.get(include=["metadatas"])
    
    seen = {}
    for meta in all_items.get("metadatas", []):
        h = meta.get("source_hash", "")
        name = meta.get("source", "Unknown")
        if h not in seen:
            seen[h] = {"id": h, "name": name, "chunks": 0}
        seen[h]["chunks"] += 1

    return list(seen.values())


# ==========================================
# DELETE A DOCUMENT BY HASH
# ==========================================

def delete_document(doc_hash: str) -> dict:
    collection = get_collection()
    existing = collection.get(where={"source_hash": doc_hash})
    if not existing["ids"]:
        return {"deleted": False, "reason": "Document not found"}
    
    name = existing["metadatas"][0].get("source", "Unknown") if existing["metadatas"] else "Unknown"
    collection.delete(ids=existing["ids"])
    return {"deleted": True, "name": name, "chunks_removed": len(existing["ids"])}


# ==========================================
# HEALTH CHECK
# ==========================================

def check_health() -> dict:
    health = {"status": "ok", "chromadb": "ok", "ollama": "unknown"}
    
    try:
        collection = get_collection()
        collection.count()
        health["chromadb"] = "ok"
    except Exception as e:
        health["chromadb"] = f"error: {str(e)}"
        health["status"] = "degraded"

    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        health["ollama"] = "ok"
        models = [m["name"] for m in r.json().get("models", [])]
        health["ollama_models"] = models
    except Exception as e:
        health["ollama"] = f"error: {str(e)}"
        health["status"] = "degraded"

    return health
