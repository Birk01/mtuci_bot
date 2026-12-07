# AGENTS.md — mtuci_bot

RAG-чатбот для документов МТУСИ (учебный проект по ML).

## Стек
- Python 3.12 (venv в `.venv/`)
- marker-pdf — парсинг PDF → Markdown
- sentence-transformers (`intfloat/multilingual-e5-base`) — эмбеддинги
- FAISS (faiss-cpu, IndexFlatL2) — векторный поиск
- Streamlit — веб-интерфейс

## Запуск
```bash
source .venv/bin/activate
streamlit run app.py
```
Для Mac M5: `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Архитектура
- `parse.py` — PDF → `output/combined.md`
- `build_index.py` — чанки + `output/index.faiss`, `output/chunks.json`
- `rag.py` — класс `RAGBot` (search + generate)
- `app.py` — Streamlit-фронтенд
- `pdfs/` — исходные документы

## Особенности
- Порядок: сначала `parse.py`, затем `build_index.py`, иначе `rag.py` падает (`FileNotFoundError`).
- FAISS IndexFlatL2: меньше distance = ближе. Порог отсечки сейчас 10.0 (см. `rag.py:87`).
- Эмбеддинги русскоязычные — не менять модель на англоязычную.
