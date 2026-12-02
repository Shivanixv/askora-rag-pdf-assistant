import os
import uuid
from typing import List, Dict

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

APP_NAME = "Askora"
EMBED_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 180
TOP_K = 5

st.set_page_config(
    page_title="Askora · Chat with your PDFs",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#172033; --muted:#718096; --line:#e8edf5; --purple:#6d5ce8; --mint:#dff8ee; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(135deg,#f7f8ff 0%,#fbfcff 55%,#f2fbf8 100%); }
.block-container { padding-top:2.1rem; max-width:1250px; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.6rem; }
.hero { padding:1.55rem 1.8rem; border:1px solid #e8e8fb; border-radius:24px;
        background:linear-gradient(115deg,#fff 0%,#f3f1ff 62%,#eafaf4 100%);
        box-shadow:0 12px 40px rgba(48,55,110,.06); margin-bottom:1.2rem; }
.eyebrow { color:#6d5ce8; font-size:.76rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
.hero h1 { font-size:2.5rem; margin:.25rem 0 .35rem; color:#18213a; }
.hero p { color:#667085; margin:0; font-size:1.02rem; max-width:700px; }
.pill { display:inline-block; padding:.35rem .7rem; margin:.75rem .35rem 0 0; border-radius:999px;
        background:#fff; border:1px solid #e6e8f5; color:#59627b; font-size:.78rem; font-weight:600; }
.metric { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; }
.metric .num { font:800 1.35rem 'Manrope'; color:#6d5ce8; }
.metric .lbl { color:#778198; font-size:.8rem; margin-top:.1rem; }
.panel { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.1rem 1.2rem; }
.small-muted { color:#7b8498; font-size:.84rem; }
.source-card { background:#f8f9ff; border:1px solid #e8eaf7; border-radius:12px; padding:.7rem .85rem; margin:.45rem 0; }
div.stButton > button { border-radius:12px; font-weight:700; min-height:2.65rem; }
div.stButton > button[kind="primary"] { background:#6d5ce8; border-color:#6d5ce8; }
.stTextInput input, .stTextArea textarea { border-radius:12px !important; }
[data-testid="stChatMessage"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.7rem 1rem; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

def get_client():
    api_key = st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

def extract_pages(uploaded_file) -> List[Dict]:
    reader = PdfReader(uploaded_file)
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_no, "text": text})
    return pages

def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(size * .72), end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def embed_texts(client, texts, task_type):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [item.values for item in response.embeddings]

def build_index(client, uploaded_files):
    documents, metadatas, ids = [], [], []
    for file in uploaded_files:
        pages = extract_pages(file)
        for page in pages:
            for chunk_index, chunk in enumerate(split_text(page["text"])):
                documents.append(chunk)
                metadatas.append({
                    "source": file.name,
                    "page": int(page["page"]),
                    "chunk": int(chunk_index + 1),
                })
                ids.append(str(uuid.uuid4()))
    if not documents:
        raise ValueError("No selectable text was found. This version needs text-based PDFs; scanned PDFs need OCR.")
    vectors = []
    batch_size = 48
    for i in range(0, len(documents), batch_size):
        vectors.extend(embed_texts(client, documents[i:i + batch_size], "RETRIEVAL_DOCUMENT"))
    db = chromadb.Client()
    collection = db.create_collection(
        name=f"askora_{uuid.uuid4().hex[:12]}",
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)
    return db, collection, len(documents)

def answer_question(client, collection, question):
    query_vector = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    if not docs:
        return "I couldn't find relevant information in the uploaded documents.", []
    context_parts = []
    sources = []
    for doc, meta, distance in zip(docs, metas, distances):
        label = f'{meta["source"]}, page {meta["page"]}'
        context_parts.append(f"[Source: {label}]\n{doc}")
        sources.append({"label": label, "distance": float(distance), "excerpt": doc[:260]})
    context = "\n\n---\n\n".join(context_parts)
    prompt = f"""You are Askora, a careful document question-answering assistant.
Answer the user's question using ONLY the supplied document context.
If the answer is not present, say clearly that the uploaded documents do not contain enough information.
Do not invent facts. Keep the answer clear and useful.
Cite supporting sources inline using [filename, page N].
If sources disagree, point out the difference.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""
    response = client.models.generate_content(
        model=DEFAULT_CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return response.text or "I couldn't generate an answer. Please try again.", sources

# Sidebar
with st.sidebar:
    st.markdown("## ✦ Askora")
    st.caption("Your documents, ready to talk.")
    st.markdown("---")
    st.markdown("### 🔐 Connect Gemini")
    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        st.success("API key loaded from environment.")
        st.session_state["api_key"] = env_key
    else:
        api_key_input = st.text_input("Gemini API key", type="password", placeholder="Paste your API key")
        if api_key_input:
            st.session_state["api_key"] = api_key_input.strip()
        st.caption("Your key stays in this session. Never commit it to GitHub.")
    st.markdown("---")
    st.markdown("### 📄 Your documents")
    uploaded = st.file_uploader(
        "Upload text-based PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDFs. Scanned image-only PDFs are not supported in this starter version.",
    )
    index_clicked = st.button("✦  Process documents", type="primary", use_container_width=True)
    if st.button("Clear workspace", use_container_width=True):
        for key in ["collection", "db", "chunk_count", "indexed_names", "messages"]:
            st.session_state.pop(key, None)
        st.rerun()
    st.markdown("---")
    st.markdown("**How it works**")
    st.caption("PDF → text chunks → Gemini embeddings → ChromaDB search → Gemini answer")
    st.caption("Model: " + DEFAULT_CHAT_MODEL)

# Header
st.markdown("""
<div class="hero">
  <div class="eyebrow">DOCUMENT INTELLIGENCE · POWERED BY RAG</div>
  <h1>Ask your PDFs anything<span style="color:#6d5ce8">.</span></h1>
  <p>Turn long documents into a conversation. Ask questions, find relevant passages, and get grounded answers with page references.</p>
  <span class="pill">✦ Retrieval-Augmented Generation</span>
  <span class="pill">⌕ Semantic search</span>
  <span class="pill">↗ Source citations</span>
</div>
""", unsafe_allow_html=True)

if index_clicked:
    client = get_client()
    if client is None:
        st.error("Add your Gemini API key in the sidebar or set GEMINI_API_KEY in your environment.")
    elif not uploaded:
        st.warning("Upload at least one PDF before processing.")
    else:
        try:
            with st.spinner("Reading PDFs, creating embeddings and building your searchable index…"):
                db, collection, count = build_index(client, uploaded)
            st.session_state["db"] = db
            st.session_state["collection"] = collection
            st.session_state["chunk_count"] = count
            st.session_state["indexed_names"] = [f.name for f in uploaded]
            st.session_state["messages"] = []
            st.success(f"Ready! Indexed {count} text chunks from {len(uploaded)} PDF(s).")
        except Exception as exc:
            st.error(f"Couldn't process the documents: {exc}")

collection = st.session_state.get("collection")
chunk_count = st.session_state.get("chunk_count", 0)
names = st.session_state.get("indexed_names", [])

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f'<div class="metric"><div class="num">{len(names)}</div><div class="lbl">PDF documents indexed</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric"><div class="num">{chunk_count}</div><div class="lbl">Searchable text chunks</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric"><div class="num">Gemini</div><div class="lbl">Embedding + answer engine</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.65, 1], gap="large")
with left:
    st.markdown("### 💬 Document chat")
    if not collection:
        st.markdown("""
        <div class="panel">
          <h3 style="margin-top:.1rem">Your workspace is ready</h3>
          <p class="small-muted">1. Add your Gemini API key in the sidebar.<br>
          2. Upload one or more text-based PDFs.<br>
          3. Click <b>Process documents</b> and start asking questions.</p>
        </div>
        """, unsafe_allow_html=True)
        st.info("Try asking: “Summarise the main ideas”, “What are the key dates?”, or “Explain the conclusion in simple terms.”")
    else:
        for message in st.session_state.get("messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("View retrieved sources"):
                        for src in message["sources"]:
                            st.markdown(f"**{src['label']}**")
                            st.caption(src["excerpt"] + ("…" if len(src["excerpt"]) == 260 else ""))
        question = st.chat_input("Ask a question about your documents…")
        if question:
            st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                client = get_client()
                try:
                    with st.spinner("Searching your documents and drafting an answer…"):
                        answer, sources = answer_question(client, collection, question)
                    st.markdown(answer)
                    if sources:
                        with st.expander("View retrieved sources"):
                            for src in sources:
                                st.markdown(f"**{src['label']}**")
                                st.caption(src["excerpt"] + ("…" if len(src["excerpt"]) == 260 else ""))
                    st.session_state["messages"].append({
                        "role": "assistant", "content": answer, "sources": sources
                    })
                except Exception as exc:
                    error_text = f"Something went wrong: {exc}"
                    st.error(error_text)
                    st.session_state["messages"].append({"role": "assistant", "content": error_text})

with right:
    st.markdown("### 📚 Knowledge base")
    if names:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        for name in names:
            st.markdown(f'<div class="source-card">📄 <b>{name}</b><br><span class="small-muted">Added to this session index</span></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="panel"><p class="small-muted">Your uploaded files will appear here after processing.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("### ✨ What makes Askora useful?")
    st.markdown("""
    <div class="panel">
      <p>🔎 <b>Meaning-based retrieval</b><br><span class="small-muted">Finds relevant passages, not just matching keywords.</span></p>
      <p>🧠 <b>Grounded answers</b><br><span class="small-muted">Uses retrieved document context to reduce unsupported answers.</span></p>
      <p>📌 <b>Traceable sources</b><br><span class="small-muted">Shows the PDF and page for retrieved passages.</span></p>
      <p style="margin-bottom:0">🔒 <b>Session workspace</b><br><span class="small-muted">Documents are indexed in memory for this app session.</span></p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><div style='text-align:center;color:#98a1b3;font-size:.78rem'>ASKORA · A STUDENT RAG PROJECT · BUILT WITH PYTHON, GEMINI & CHROMADB</div>", unsafe_allow_html=True)
