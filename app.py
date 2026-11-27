import streamlit as st
import requests
import chromadb
import hashlib

from pypdf import PdfReader
from io import BytesIO


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Qwen Advanced RAG",
    page_icon="🤖",
    layout="wide"
)

CHAT_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text"

OLLAMA_URL = "http://localhost:11434"

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "qwen_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TOP_K = 5


# ==========================================
# 2. CHROMADB INITIALIZATION
# ==========================================

@st.cache_resource
def initialize_chromadb():

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    return collection


collection = initialize_chromadb()


# ==========================================
# 3. OLLAMA EMBEDDING
# ==========================================

def get_embeddings(texts):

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
# 4. PDF HASH
# ==========================================

def calculate_hash(file_bytes):

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ==========================================
# 5. TEXT CHUNKING
# ==========================================

def split_text(text):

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
# 6. PDF EXTRACTION
# ==========================================

def extract_pdf(file):

    reader = PdfReader(
        BytesIO(file)
    )

    extracted_data = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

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
# 7. PROCESS MULTIPLE PDFs
# ==========================================

def process_all_pdfs(uploaded_files):

    total_chunks = 0

    active_hashes = []

    progress = st.progress(0)

    status = st.empty()

    for file_index, uploaded_file in enumerate(
        uploaded_files
    ):

        filename = uploaded_file.name

        file_bytes = uploaded_file.getvalue()

        file_hash = calculate_hash(file_bytes)

        active_hashes.append(file_hash)

        status.info(
            f"Processing {filename}..."
        )

        try:

            # Remove previous chunks for this exact PDF
            existing = collection.get(
                where={
                    "source_hash": file_hash
                }
            )

            if existing["ids"]:

                collection.delete(
                    ids=existing["ids"]
                )

            # Extract PDF text
            extracted_data = extract_pdf(file_bytes)

            if not extracted_data:
                st.warning(
                    f"No extractable text found in {filename}"
                )

                continue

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

                ids.append(
                    f"{file_hash}_{index}"
                )

            # Generate embeddings in batches
            batch_size = 32

            for i in range(
                0,
                len(documents),
                batch_size
            ):

                batch_docs = documents[
                    i:i + batch_size
                ]

                batch_metadata = metadatas[
                    i:i + batch_size
                ]

                batch_ids = ids[
                    i:i + batch_size
                ]

                embeddings = get_embeddings(
                    batch_docs
                )

                collection.add(

                    ids=batch_ids,

                    documents=batch_docs,

                    metadatas=batch_metadata,

                    embeddings=embeddings

                )

            total_chunks += len(documents)

            st.success(
                f"Processed: {filename} ({len(documents)} chunks)"
            )

        except Exception as e:

            st.error(
                f"Error processing {filename}: {str(e)}"
            )

        progress.progress(
            (file_index + 1) / len(uploaded_files)
        )

    status.success("PDF processing completed!")

    return active_hashes, total_chunks


# ==========================================
# 8. RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(question, active_hashes):

    query_embedding = get_embeddings(
        [question]
    )[0]

    results = collection.query(

        query_embeddings=[
            query_embedding
        ],

        n_results=TOP_K,

        where={
            "source_hash": {
                "$in": active_hashes
            }
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]

    )

    return results


# ==========================================
# 9. QWEN CHAT RESPONSE
# ==========================================

def generate_answer(question, documents):

    context_parts = []

    for index, doc in enumerate(documents):

        metadata = doc["metadata"]

        context_parts.append(

            f"""
            Source: {metadata.get('source')}
            Page: {metadata.get('page')}

            Content:
            {doc['text']}
            """

        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an intelligent PDF assistant.

Answer the user's question using ONLY
the information provided in the context.

Rules:

1. Do not invent information.
2. If the answer is unavailable, say:
   "This information is not available
   in the uploaded documents."
3. Give clear and simple answers.
4. When possible, mention the source PDF
   and page number.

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

            "messages": [

                {
                    "role": "user",
                    "content": prompt
                }

            ],

            "stream": False

        },

        timeout=180

    )

    response.raise_for_status()

    return response.json()["message"]["content"]


# ==========================================
# 10. STREAMLIT SESSION STATE
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


if "active_hashes" not in st.session_state:

    st.session_state.active_hashes = []


if "total_chunks" not in st.session_state:

    st.session_state.total_chunks = 0


# ==========================================
# 11. SIDEBAR - MULTIPLE PDF UPLOAD
# ==========================================

st.sidebar.title("📄 Upload Multiple PDFs")

uploaded_files = st.sidebar.file_uploader(

    "Choose your PDF files",

    type=["pdf"],

    accept_multiple_files=True

)

if uploaded_files:

    st.sidebar.success(
        f"{len(uploaded_files)} PDF(s) selected!"
    )

    for file in uploaded_files:

        st.sidebar.caption(
            f"📄 {file.name}"
        )

    if st.sidebar.button(
        "🚀 Process All PDFs",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Processing all PDFs..."
            ):

                active_hashes, total_chunks = process_all_pdfs(
                    uploaded_files
                )

                st.session_state.active_hashes = active_hashes

                st.session_state.total_chunks = total_chunks

                st.session_state.messages = []

            st.sidebar.success(
                "All PDFs processed successfully!"
            )

            st.rerun()

        except Exception as e:

            st.sidebar.error(
                str(e)
            )


# ==========================================
# 12. DOCUMENT STATISTICS
# ==========================================

if st.session_state.active_hashes:

    st.sidebar.markdown("---")

    st.sidebar.subheader(
        "📊 Document Statistics"
    )

    st.sidebar.metric(
        "Total PDFs",
        len(st.session_state.active_hashes)
    )

    st.sidebar.metric(
        "Total Chunks",
        st.session_state.total_chunks
    )


# ==========================================
# 13. MAIN CHAT INTERFACE
# ==========================================

st.title("🤖 Qwen Advanced RAG")

st.caption(
    "Ask questions across your uploaded PDF documents."
)


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        # Display citations for assistant messages

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown(
                    "### 📚 Sources Used"
                )

                for index, source in enumerate(sources):

                    with st.expander(
                        f"Source {index + 1}: {source['filename']} | Page {source['page']}"
                    ):

                        st.write(
                            "**PDF:**",
                            source["filename"]
                        )

                        st.write(
                            "**Page:**",
                            source["page"]
                        )

                        st.write(
                            "**Distance Score:**",
                            round(source["distance"], 4)
                        )

                        st.write(
                            "**Retrieved Text:**"
                        )

                        st.write(
                            source["text"]
                        )


# ==========================================
# 14. USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask questions across your PDFs..."
)


if question:

    if not st.session_state.active_hashes:

        st.warning(
            "Please upload and process your PDFs first."
        )

    else:

        # Display user question

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Qwen is searching your PDFs..."
            ):

                try:

                    # Retrieve relevant chunks

                    results = retrieve_documents(

                        question,

                        st.session_state.active_hashes

                    )

                    documents = []

                    sources = []

                    retrieved_docs = results.get(
                        "documents", [[]]
                    )[0]

                    retrieved_metadata = results.get(
                        "metadatas", [[]]
                    )[0]

                    retrieved_distances = results.get(
                        "distances", [[]]
                    )[0]

                    for text, metadata, distance in zip(

                        retrieved_docs,

                        retrieved_metadata,

                        retrieved_distances

                    ):

                        documents.append({

                            "text": text,

                            "metadata": metadata

                        })

                        sources.append({

                            "filename": metadata.get(
                                "source", "Unknown"
                            ),

                            "page": metadata.get(
                                "page", "Unknown"
                            ),

                            "text": text,

                            "distance": float(distance)

                        })

                    if not documents:

                        answer = (
                            "No relevant information was found "
                            "in the uploaded PDFs."
                        )

                    else:

                        answer = generate_answer(
                            question,
                            documents
                        )

                    st.markdown(answer)

                    # Display citations

                    if sources:

                        st.markdown(
                            "### 📚 Sources Used"
                        )

                        for index, source in enumerate(sources):

                            with st.expander(

                                f"Source {index + 1}: "
                                f"{source['filename']} "
                                f"(Page {source['page']})"

                            ):

                                st.write(
                                    "**PDF Name:**",
                                    source["filename"]
                                )

                                st.write(
                                    "**Page Number:**",
                                    source["page"]
                                )

                                st.write(
                                    "**Distance Score:**",
                                    round(
                                        source["distance"],
                                        4
                                    )
                                )

                                st.write(
                                    "**Retrieved Content:**"
                                )

                                st.write(
                                    source["text"]
                                )

                    # Save chat history

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": answer,

                        "sources": sources

                    })

                except Exception as e:

                    error_message = (
                        f"Something went wrong: {str(e)}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": error_message,

                        "sources": []

                    })


# ==========================================
# 15. CLEAR CHAT
# ==========================================

if st.sidebar.button(
    "🗑️ Clear Chat",
    use_container_width=True
):

    st.session_state.messages = []

    st.rerun()