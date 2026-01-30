# Repository Guidelines

## Project Structure & Module Organization
- `app.py` is the Streamlit entry point and contains the RAG workflow (PDF ingest, embeddings, retrieval, and chat UI).
- `data/pdfs/` holds bundled sample PDFs; `data/pdfs/README.md` documents their provenance.
- `scripts/` contains helper scripts (e.g., `scripts/download_pypdf_samples.sh` to fetch sample PDFs).
- `Images/` stores demo screenshots used in `README.md`.
- `.chroma/` is a local vector store created at runtime; treat it as generated data.

## Build, Test, and Development Commands
```bash
python3 -m pip install -r requirements.txt  # install dependencies
export OPENAI_API_KEY="YOUR_KEY_HERE"       # or set via .env
streamlit run app.py                         # run the app locally
```
Optional sample data:
```bash
bash scripts/download_pypdf_samples.sh       # download additional sample PDFs
```

## Coding Style & Naming Conventions
- Use 4-space indentation for Python and keep functions small and focused.
- Prefer explicit, descriptive names (e.g., `load_pdfs`, `build_retriever`).
- Keep Streamlit UI blocks grouped and readable; avoid deeply nested logic in the UI section.
- If you add new scripts, name them with verbs (e.g., `download_*.sh`, `clean_*.sh`).

## Testing Guidelines
- There is no automated test suite currently. If you add tests, place them under `tests/` and name files `test_*.py`.
- Manual verification: run `streamlit run app.py`, index a PDF from `data/pdfs/`, and ask a question to confirm retrieval and citations.

## Commit & Pull Request Guidelines
- Git history does not yet establish a convention; use short, imperative commit messages (e.g., “Add PDF chunking config”).
- PRs should include: a brief summary, how to run/verify changes, and screenshots for UI changes.

## Security & Configuration Tips
- Do not commit secrets. Use `.env` for `OPENAI_API_KEY` and keep it local.
- `.chroma/` can be deleted to reset the vector store during troubleshooting.
