# ✦ Askora — Chat with your PDFs

Askora is a Retrieval-Augmented Generation (RAG) application that lets you upload PDF documents and ask questions in natural language. It retrieves relevant passages from your documents using semantic search, then uses Google's Gemini model to generate answers grounded in those passages.

## Preview

A clean Streamlit interface with:
- Multi-PDF upload
- PDF text extraction and chunking
- Gemini embeddings
- ChromaDB vector search
- Gemini-powered answers
- Retrieved-source previews with PDF page references
- Chat history for the current session

## Tech stack

- **Python** — application logic
- **Streamlit** — interactive web UI
- **Google Gemini API** — text embeddings and answer generation
- **ChromaDB** — vector database
- **pypdf** — PDF text extraction

## RAG workflow

```text
PDF upload
   ↓
Text extraction (pypdf)
   ↓
Text chunking (overlapping chunks)
   ↓
Gemini embedding model
   ↓
ChromaDB vector collection
   ↓
User question → query embedding
   ↓
Semantic similarity search
   ↓
Top relevant passages + source metadata
   ↓
Gemini generates a grounded answer with citations
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/askora-rag-pdf-assistant.git
cd askora-rag-pdf-assistant
```

### 2. Create and activate a virtual environment

**Windows**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

Copy `.env.example` to `.env` and replace the placeholder:

```env
GEMINI_API_KEY=your_actual_key
GEMINI_MODEL=gemini-2.5-flash
```

Get a key from [Google AI Studio](https://aistudio.google.com/). Keep `.env` private; it is excluded from Git.

### 5. Start the app

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this project to a public GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create a new app and select your repository and `app.py`.
4. In the app's **Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "your_actual_key"
GEMINI_MODEL = "gemini-2.5-flash"
```

5. Deploy.

Never put API keys in source code, README files, screenshots, or GitHub commits.

## Example questions

- Summarise this document in five bullet points.
- What problem is this document trying to solve?
- List the important dates and explain their significance.
- Compare the approaches described in sections 2 and 3.
- What does the document say about its limitations?

## Current limitations

- This starter version extracts selectable text from PDFs. Scanned/image-only PDFs require OCR and are not supported yet.
- The vector collection and chat history are session-based; reprocess files after a fresh app session.
- A Gemini API key and internet connection are required for embeddings and answer generation.
- Answers depend on the quality and content of the uploaded documents. Always verify important information against the original PDF.
- Large PDFs may take longer to process and use more API quota.

## Future improvements

- OCR support for scanned PDFs
- Persistent user workspaces and document collections
- File-level delete and document management
- Streaming answers
- Better evaluation using a curated question-and-answer test set
- Authentication and per-user storage

## Responsible use

Do not upload confidential, personal, medical, financial, or otherwise sensitive documents to a public demo. This is an educational project, not a substitute for professional advice or verification.

## Author

**Shivani Chetan Lalage**  
GitHub: [@Shivanixv](https://github.com/Shivanixv)

---

*Built as a learning project to explore Generative AI, RAG, embeddings, vector databases and Python application development.*
