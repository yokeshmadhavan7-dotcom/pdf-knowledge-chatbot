"""
PDF Knowledge Chatbot
A Streamlit RAG app: upload PDFs, chunk them semantically, embed with Google
Gemini, index with FAISS, and chat with the documents using Gemini.

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
import time

import numpy as np
import streamlit as st
from pypdf import PdfReader
import google.generativeai as genai
import faiss

# --------------------------------------------------------------------------
# Page config + styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Knowledge Chatbot",
    page_icon="💬",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0b0e17;
    }
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #a78bfa;
    }
    .subtitle {
        color: #9ca3af;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    .feature-card {
        background-color: #161b2c;
        border: 1px solid #2a3150;
        border-radius: 12px;
        padding: 1.4rem;
        height: 100%;
    }
    .feature-card h3 {
        color: #e5e7eb;
        margin-top: 0.6rem;
    }
    .feature-card p {
        color: #9ca3af;
        font-size: 0.92rem;
    }
    .getting-started {
        background-color: #1b2440;
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        color: #c7d2fe;
        margin-top: 1.5rem;
    }
    .source-chunk {
        background-color: #161b2c;
        border: 1px solid #2a3150;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: #9ca3af;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "chunks": [],          # list[str]
    "chunk_meta": [],      # list[dict] (source filename, chunk index)
    "index": None,         # faiss index
    "embeddings_ready": False,
    "messages": [],        # chat history
    "api_key": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

EMBED_MODEL = "models/text-embedding-004"
CHAT_MODEL = "gemini-2.0-flash"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes, filename: str) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def recursive_character_split(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[str]:
    """A dependency-free recursive character splitter, similar in spirit to
    LangChain's RecursiveCharacterTextSplitter: tries to split on the
    largest semantic boundary first (paragraphs, then lines, then
    sentences, then words) before falling back to raw characters."""
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(text: str, seps: list[str]) -> list[str]:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        if not seps:
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        sep = seps[0]
        if sep == "":
            pieces = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        else:
            pieces = text.split(sep)

        chunks = []
        current = ""
        for piece in pieces:
            candidate = current + (sep if current else "") + piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece) > chunk_size:
                    chunks.extend(split_text(piece, seps[1:]))
                    current = ""
                else:
                    current = piece
        if current:
            chunks.append(current)
        return chunks

    raw_chunks = split_text(text, separators)

    # add overlap
    overlapped = []
    for i, c in enumerate(raw_chunks):
        if i == 0 or chunk_overlap == 0:
            overlapped.append(c)
        else:
            prev_tail = raw_chunks[i - 1][-chunk_overlap:]
            overlapped.append(prev_tail + c)
    return [c.strip() for c in overlapped if c.strip()]


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    """Batch-embed a list of texts via the Gemini embedding API."""
    vectors = []
    batch_size = 20
    progress = st.progress(0.0, text="Generating embeddings...")
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = genai.embed_content(
            model=EMBED_MODEL,
            content=batch,
            task_type=task_type,
        )
        vectors.extend(result["embedding"])
        progress.progress(min(1.0, (i + batch_size) / len(texts)))
    progress.empty()
    return np.array(vectors, dtype="float32")


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized inner product
    faiss.normalize_L2(vectors)
    index.add(vectors)
    return index


def search_similar(query: str, k: int = 4) -> list[tuple[str, dict, float]]:
    query_vec = embed_texts([query], task_type="retrieval_query")
    faiss.normalize_L2(query_vec)
    scores, indices = st.session_state.index.search(query_vec, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append((st.session_state.chunks[idx], st.session_state.chunk_meta[idx], float(score)))
    return results


def generate_answer(question: str, context_chunks: list[tuple[str, dict, float]]) -> str:
    context_text = "\n\n---\n\n".join(
        f"[Source: {meta['source']}, chunk {meta['chunk_index']}]\n{chunk}"
        for chunk, meta, _ in context_chunks
    )
    prompt = f"""You are a helpful assistant answering questions using only the
provided document context. If the answer isn't in the context, say so honestly.

Context:
{context_text}

Question: {question}

Answer clearly and concisely, citing which source/chunk you used when relevant."""

    model = genai.GenerativeModel(CHAT_MODEL)
    response = model.generate_content(prompt, stream=True)
    return response


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.caption("Configure settings, upload your PDF documents, and index them.")
    st.divider()

    st.markdown("#### 🔑 Google Gemini API Key")
    api_key_input = st.text_input(
        "Enter Gemini API Key",
        type="password",
        value=st.session_state.api_key,
        help="Get a key at https://aistudio.google.com/apikey",
    )
    if api_key_input:
        st.session_state.api_key = api_key_input
        genai.configure(api_key=api_key_input)

    st.divider()

    st.markdown("#### 📁 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Max 50MB per file",
    )

    if st.button("⬆️ Upload & Index", use_container_width=True, type="primary"):
        if not st.session_state.api_key:
            st.error("Please enter your Gemini API key first.")
        elif not uploaded_files:
            st.error("Please choose at least one PDF file.")
        else:
            with st.spinner("Reading and chunking documents..."):
                all_chunks, all_meta = [], []
                for f in uploaded_files:
                    text = extract_text_from_pdf(f.read(), f.name)
                    chunks = recursive_character_split(text)
                    for i, c in enumerate(chunks):
                        all_chunks.append(c)
                        all_meta.append({"source": f.name, "chunk_index": i})

            if not all_chunks:
                st.error("Couldn't extract any text from the uploaded PDF(s).")
            else:
                try:
                    vectors = embed_texts(all_chunks, task_type="retrieval_document")
                    st.session_state.index = build_faiss_index(vectors)
                    st.session_state.chunks = all_chunks
                    st.session_state.chunk_meta = all_meta
                    st.session_state.embeddings_ready = True
                    st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

    st.caption("50MB per file • PDF")

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.markdown('<div class="main-title">💬 PDF Knowledge Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Interact semantically with your documents using advanced RAG and Google Gemini</div>',
    unsafe_allow_html=True,
)

if not st.session_state.embeddings_ready:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """<div class="feature-card">
                <div style="font-size:1.8rem;">📂</div>
                <h3>1. Upload Documents</h3>
                <p>Upload one or multiple PDF documents in the sidebar.
                The system reads and pre-processes each page dynamically.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """<div class="feature-card">
                <div style="font-size:1.8rem;">⚙️</div>
                <h3>2. Semantic Chunking</h3>
                <p>Text is divided into semantic segments using a Recursive
                Character Splitting algorithm. High-performance vectors are
                generated via the Gemini API.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """<div class="feature-card">
                <div style="font-size:1.8rem;">💬</div>
                <h3>3. Contextual Chat</h3>
                <p>Ask questions naturally. The system retrieves source
                context using FAISS similarity scoring and streams answers
                using Gemini.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="getting-started">💡 <b>Getting Started:</b> Enter your '
        "<b>Google Gemini API Key</b> in the sidebar, upload PDFs, then click "
        "<b>Upload &amp; Index</b> to begin.</div>",
        unsafe_allow_html=True,
    )
else:
    # Chat interface
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 View sources"):
                    for chunk, meta, score in msg["sources"]:
                        st.markdown(
                            f'<div class="source-chunk"><b>{meta["source"]}</b> '
                            f'(chunk {meta["chunk_index"]}, score {score:.2f})<br>{chunk[:300]}...</div>',
                            unsafe_allow_html=True,
                        )

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            try:
                results = search_similar(question, k=4)
                stream = generate_answer(question, results)
                full_text = ""
                for chunk in stream:
                    if chunk.text:
                        full_text += chunk.text
                        placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)

                with st.expander("📚 View sources"):
                    for chunk, meta, score in results:
                        st.markdown(
                            f'<div class="source-chunk"><b>{meta["source"]}</b> '
                            f'(chunk {meta["chunk_index"]}, score {score:.2f})<br>{chunk[:300]}...</div>',
                            unsafe_allow_html=True,
                        )

                st.session_state.messages.append(
                    {"role": "assistant", "content": full_text, "sources": results}
                )
            except Exception as e:
                error_msg = f"Something went wrong: {e}"
                placeholder.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
