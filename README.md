# 📄 DocuMind AI - Intelligent Document Assistant

Upload PDF or TXT files, get automatic summaries, and ask questions answered from your own documents with page citations.

## Features
- Upload multiple PDF and TXT files
- Automatic summary, key topics, takeaways, dates and facts
- Chat with your documents, including follow-up questions
- Sources with file name, page number and relevance score
- Runs locally with Ollama: no API key needed

## Tech stack
Python, Streamlit, FastAPI, Pydantic, Ollama, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, PyMuPDF

## How it works
```mermaid
flowchart LR
  A[Upload file] --> B[Extract text]
  B --> C[Split into chunks]
  C --> D[Embeddings]
  D --> E[FAISS index]
  Q[Question] --> E
  E --> F[Best passages]
  F --> G[Language model]
  G --> H[Answer with citations]
```
This method is called retrieval-augmented generation (RAG). Search combines meaning (65%) and keyword matching (35%).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit screen; also starts the backend |
| `styles.py` | Theme and layout |
| `api_client.py` | Calls the backend |
| `backend.py` | FastAPI endpoints |
| `documents.py` | Reading, chunking and saving documents |
| `search.py` | Embeddings and FAISS search |
| `ai.py` | Model connection, answers and summaries |
| `config.py` | Settings |

## Run locally (Windows)
Install [Python 3.12](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then:

```
git clone https://github.com/YOUR-USERNAME/DocuMind-AI.git
cd DocuMind-AI
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull qwen3.5:2b-q4_K_M
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```
Or double-click `run.bat` (macOS/Linux: `bash run.sh`).

- App: http://localhost:8501
- **Live demo:** https://documind-ai-fd2x8gje7jmnh4whhmivbx.streamlit.app/
- API docs: http://127.0.0.1:8000/docs

## Deploy on Streamlit Community Cloud
Ollama cannot run there, so the deployed app uses Ollama Cloud.
1. Create a key at https://ollama.com/settings/keys
2. Create an app on https://share.streamlit.io with main file `app.py` and Python 3.12.
3. Add this secret:
```
OLLAMA_API_KEY = "your_key"
```

There is no login and all visitors share one document library, so do not upload private files. With a cloud key, document text is sent to Ollama's servers.

## Limitations
- Scanned PDFs and images are not read
- Answers can be wrong, so check the sources
- Single shared library, no user accounts

## Licence notes
The bundled Plus Jakarta Sans font is under the SIL Open Font License. PyMuPDF is AGPL or commercial.
