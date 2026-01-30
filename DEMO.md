# AssistantBot-RAG-v1 Demo (Upwork)

This demo proves the workflow:

1) PDF ingestion  
2) text extraction  
3) chunking  
4) embeddings with **`text-embedding-3-large`**  
5) storage + retrieval via vector DB (local **Chroma**)  
6) RAG Q&A with **citations** (filename + page)

## Prerequisites

- Python `3.9+` (recommended: `3.11+`)
- An OpenAI API key

## Setup

From the project root:

```bash
python3 -m pip install -r requirements.txt
```

Set your key (choose one):

- `.env` file:
  ```bash
  echo "OPENAI_API_KEY=YOUR_KEY_HERE" > .env
  ```
- or environment variable:
  ```bash
  export OPENAI_API_KEY="YOUR_KEY_HERE"
  ```

## Run

```bash
streamlit run app.py
```

## Demo Script (what to show)

1. Open the app in the browser.
2. Confirm the embedding model is **`text-embedding-3-large`** (used automatically by the app).
3. Index documents:
   - Click **Index bundled sample PDFs** (uses PDFs under `data/pdfs/`), or
   - Upload one or more PDFs with **Upload PDF files**.
4. Ask 3–5 questions about the indexed content.
5. Show:
   - the concise answer, and
   - **Sources** with citations (filename + page) and the retrieved chunk text.
6. (Optional) Click **Reset index (local Chroma)** and re-index to demonstrate repeatability.

## Sample PDFs

- Bundled: `data/pdfs/OneBit_OneBit_Towards_Extremely_Low-bit_LLMs.pdf`
- Optional additional samples (downloads from `py-pdf/sample-files`):
  ```bash
  ./scripts/download_pypdf_samples.sh
  ```

## Notes

- Vector DB persistence: stored locally under `.chroma/` (gitignored).
- This is a demo app; replace `data/pdfs/` with your client-provided prescribing PDFs when available.

