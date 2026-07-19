# PDF Knowledge Chatbot

A Streamlit RAG (Retrieval-Augmented Generation) app: upload PDFs, chunk them
semantically, embed with Google Gemini, index with FAISS, and chat with your
documents.

## How it works

1. **Upload Documents** — Upload one or more PDFs in the sidebar. Text is
   extracted page by page with `pypdf`.
2. **Semantic Chunking** — Extracted text is split with a recursive
   character splitter (paragraph → line → sentence → word → raw fallback),
   with overlap between chunks to preserve context at boundaries.
3. **Embedding + Indexing** — Each chunk is embedded via Gemini's
   `text-embedding-004` model and stored in a FAISS `IndexFlatIP` (cosine
   similarity via normalized inner product).
4. **Contextual Chat** — Your question is embedded and matched against the
   index (top-4 nearest chunks). Those chunks are passed as context to
   `gemini-2.0-flash`, which streams back an answer. Source chunks are
   shown in an expandable panel under each answer.

## Setup

```bash
pip install -r requirements.txt
```

## Get a Gemini API key

Create one for free at https://aistudio.google.com/apikey

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Usage

1. Paste your Gemini API key into the sidebar.
2. Upload one or more PDFs (up to ~50MB each is comfortable for this setup).
3. Click **Upload & Index** — this reads, chunks, embeds, and indexes the
   documents.
4. Once indexing finishes, a chat box appears. Ask questions naturally;
   answers stream in and cite the source chunks used.

## Notes / things you may want to tune

- `chunk_size` / `chunk_overlap` in `recursive_character_split()` (defaults:
  1000 chars / 150 overlap) — increase chunk size for documents with long,
  dense paragraphs; decrease for short, fact-dense documents.
- `k` in `search_similar()` (default 4) — how many chunks are retrieved per
  question. More chunks = more context but higher token cost per answer.
- `CHAT_MODEL` — currently `gemini-2.0-flash` for speed/cost. Swap to a more
  capable Gemini model if you need deeper reasoning over retrieved context.
- The FAISS index and chat history live only in Streamlit's session state,
  so they reset on page refresh or app restart. For persistence across
  sessions, save the FAISS index to disk (`faiss.write_index`) and reload it
  on startup.
